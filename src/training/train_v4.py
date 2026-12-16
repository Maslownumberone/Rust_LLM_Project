
from pathlib import Path
import csv
import random

import numpy as np
import torch

from PIL import Image
from torch.utils.data import (
    Dataset,
    DataLoader,
    ConcatDataset,
    WeightedRandomSampler,
)

from src.models.unet import UNet
from src.models.losses_v2 import create_focal_tversky_b
from src.datasets.dataset import CorrosionDataset
from src.datasets.augmentations import augment_image_and_mask


# ============================================================
# НАСТРОЙКИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INITIAL_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_unet_v3_b.pth"
)

HARD_NEGATIVE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "hard_negatives_v1"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "training_v4"
)

CHECKPOINT_PATH = CHECKPOINT_DIR / "best_unet_v4.pth"
HISTORY_PATH = OUTPUT_DIR / "history_v4.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 4
LEARNING_RATE = 0.00001

EPOCHS = 15
PATIENCE = 4

THRESHOLD = 0.60
SEED = 42

# Доли вероятности выбора патчей
NORMAL_PROBABILITY = 0.70
HARD_PROBABILITY = 0.30


# ============================================================
# ФИКСАЦИЯ СЛУЧАЙНОСТИ
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DATASET СЛОЖНЫХ ОТРИЦАТЕЛЬНЫХ ПРИМЕРОВ
# ============================================================

class HardNegativeDataset(Dataset):

    def __init__(self, root_dir, augment=True):
        self.root_dir = Path(root_dir)

        self.images_dir = self.root_dir / "images"
        self.masks_dir = self.root_dir / "masks"

        self.augment = augment

        self.image_files = sorted(
            self.images_dir.glob("*.png")
        )

        if not self.image_files:
            raise RuntimeError(
                f"Не найдены hard negative изображения: "
                f"{self.images_dir}"
            )

        for image_path in self.image_files:
            mask_path = self.masks_dir / image_path.name

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        image_path = self.image_files[index]
        mask_path = self.masks_dir / image_path.name

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        with Image.open(mask_path) as source:
            mask = source.convert("L")

        if image.size != mask.size:
            raise ValueError(
                f"Размер изображения и маски не совпадает: "
                f"{image_path.name}"
            )

        image_array = (
            np.asarray(image, dtype=np.float32) / 255.0
        )

        image_array = np.transpose(
            image_array,
            (2, 0, 1)
        )

        mask_array = np.asarray(
            mask,
            dtype=np.uint8
        )

        mask_array = (
            mask_array > 0
        ).astype(np.float32)

        mask_array = np.expand_dims(
            mask_array,
            axis=0
        )

        image_tensor = torch.from_numpy(
            image_array.copy()
        )

        mask_tensor = torch.from_numpy(
            mask_array.copy()
        )

        if self.augment:
            image_tensor, mask_tensor = (
                augment_image_and_mask(
                    image_tensor,
                    mask_tensor
                )
            )

        return image_tensor, mask_tensor


# ============================================================
# СОЗДАНИЕ ОБУЧАЮЩЕЙ ВЫБОРКИ
# ============================================================

def create_dataloaders():

    normal_dataset = CorrosionDataset(
        split="train",
        augment=True
    )

    hard_dataset = HardNegativeDataset(
        root_dir=HARD_NEGATIVE_DIR,
        augment=True
    )

    validation_dataset = CorrosionDataset(
        split="validation",
        augment=False
    )

    combined_dataset = ConcatDataset([
        normal_dataset,
        hard_dataset
    ])

    normal_count = len(normal_dataset)
    hard_count = len(hard_dataset)

    # Каждому обычному примеру назначаем вес,
    # соответствующий вероятности 70%.
    normal_weights = [
        NORMAL_PROBABILITY / normal_count
    ] * normal_count

    # Сложные примеры получают суммарную вероятность 30%.
    hard_weights = [
        HARD_PROBABILITY / hard_count
    ] * hard_count

    weights = torch.DoubleTensor(
        normal_weights + hard_weights
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(normal_dataset),
        replacement=True,
        generator=generator
    )

    train_loader = DataLoader(
        combined_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    print("\nСОСТАВ ВЫБОРКИ")
    print("-" * 45)
    print(f"Обычных патчей: {normal_count}")
    print(f"Сложных патчей: {hard_count}")
    print(f"Всего доступно: {len(combined_dataset)}")
    print(f"Патчей за эпоху: {len(train_loader) * BATCH_SIZE}")
    print(
        f"Вероятность обычных: "
        f"{NORMAL_PROBABILITY * 100:.0f}%"
    )
    print(
        f"Вероятность сложных: "
        f"{HARD_PROBABILITY * 100:.0f}%"
    )

    return train_loader, validation_loader


# ============================================================
# ЗАГРУЗКА НАЧАЛЬНОЙ МОДЕЛИ
# ============================================================

def create_model():

    model = UNet().to(DEVICE)

    state_dict = torch.load(
        INITIAL_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    return model


# ============================================================
# ОБУЧЕНИЕ ОДНОЙ ЭПОХИ
# ============================================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0

    for images, masks in loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        masks = masks.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = criterion(
            logits,
            masks
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# ============================================================
# ОЦЕНКА НА VALIDATION
# ============================================================

def validate(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0

    dice_scores = []
    iou_scores = []

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            masks = masks.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(images)

            loss = criterion(
                logits,
                masks
            )

            total_loss += loss.item()

            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities >= THRESHOLD
            ).float()

            dimensions = (1, 2, 3)

            intersection = torch.sum(
                predictions * masks,
                dim=dimensions
            )

            pred_sum = torch.sum(
                predictions,
                dim=dimensions
            )

            mask_sum = torch.sum(
                masks,
                dim=dimensions
            )

            eps = 1e-7

            dice = (
                2 * intersection + eps
            ) / (
                pred_sum + mask_sum + eps
            )

            union = (
                pred_sum
                + mask_sum
                - intersection
            )

            iou = (
                intersection + eps
            ) / (
                union + eps
            )

            dice_scores.extend(
                dice.cpu().tolist()
            )

            iou_scores.extend(
                iou.cpu().tolist()
            )

    return {
        "loss": total_loss / len(loader),
        "dice": float(np.mean(dice_scores)),
        "iou": float(np.mean(iou_scores))
    }


# ============================================================
# СОХРАНЕНИЕ ИСТОРИИ
# ============================================================

def save_history(history):

    with open(
        HISTORY_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "validation_loss",
                "validation_dice",
                "validation_iou"
            ]
        )

        writer.writeheader()
        writer.writerows(history)


# ============================================================
# ОСНОВНОЕ ОБУЧЕНИЕ
# ============================================================

def main():

    set_seed(SEED)

    if not INITIAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Не найдены начальные веса: "
            f"{INITIAL_MODEL_PATH}"
        )

    if not HARD_NEGATIVE_DIR.exists():
        raise FileNotFoundError(
            f"Не найдена выборка сложных примеров: "
            f"{HARD_NEGATIVE_DIR}"
        )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("ОБУЧЕНИЕ U-NET V4")
    print("=" * 65)

    print(f"Устройство: {DEVICE}")
    print(f"Начальные веса: {INITIAL_MODEL_PATH.name}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Порог оценки: {THRESHOLD}")

    train_loader, validation_loader = (
        create_dataloaders()
    )

    model = create_model()

    criterion = create_focal_tversky_b().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_dice = -1.0
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "-" * 65)
        print(f"ЭПОХА {epoch}/{EPOCHS}")
        print("-" * 65)

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        validation_metrics = validate(
            model,
            validation_loader,
            criterion
        )

        validation_loss = validation_metrics["loss"]
        validation_dice = validation_metrics["dice"]
        validation_iou = validation_metrics["iou"]

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {validation_loss:.4f}")
        print(f"Validation Dice: {validation_dice:.4f}")
        print(f"Validation IoU: {validation_iou:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_dice": validation_dice,
            "validation_iou": validation_iou
        })

        if validation_dice > best_dice:

            best_dice = validation_dice
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                CHECKPOINT_PATH
            )

            print(
                f"Сохранена лучшая модель: "
                f"{CHECKPOINT_PATH.name}"
            )

        else:

            epochs_without_improvement += 1

            print(
                f"Нет улучшения: "
                f"{epochs_without_improvement}/{PATIENCE}"
            )

        save_history(history)

        if epochs_without_improvement >= PATIENCE:

            print(
                f"\nEarly stopping: "
                f"{PATIENCE} эпох без улучшения."
            )

            break

    print("\n" + "=" * 65)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 65)

    print(f"Лучшая эпоха: {best_epoch}")
    print(f"Лучший Validation Dice: {best_dice:.4f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"История: {HISTORY_PATH}")

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
