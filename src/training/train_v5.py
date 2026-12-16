
from pathlib import Path
import csv
import random

import numpy as np
import torch
from torch.utils.data import (
    Dataset,
    DataLoader,
    ConcatDataset,
    WeightedRandomSampler
)
from PIL import Image, ImageEnhance


from src.models.unet import UNet
from src.models.losses_v2 import create_focal_tversky_b
from src.datasets.dataset import CorrosionDataset


# ============================================================
# НАСТРОЙКИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

HARD_NEGATIVES_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "hard_negatives_v5"
)

CHECKPOINT_V4 = (
    PROJECT_ROOT / "models" / "checkpoints"
    / "best_unet_v4.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "models" / "checkpoints"
)

HISTORY_DIR = (
    PROJECT_ROOT / "outputs" / "training_v5"
)

BEST_CHECKPOINT = OUTPUT_DIR / "best_unet_v5.pth"
LAST_CHECKPOINT = OUTPUT_DIR / "last_unet_v5.pth"

HISTORY_FILE = HISTORY_DIR / "history_v5.csv"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Параметры обучения
EPOCHS = 15
BATCH_SIZE = 4
LEARNING_RATE = 0.00001
PATIENCE = 4

# Параметры Hard Negative Mining
NORMAL_WEIGHT = 0.70
HARD_WEIGHT = 0.30

# Порог классификации
THRESHOLD = 0.8

PATCH_SIZE = 512
SEED = 42


# ============================================================
# ФИКСАЦИЯ СЛУЧАЙНОСТИ
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DATASET ДЛЯ HARD NEGATIVES
# ============================================================

class HardNegativeDataset(Dataset):

    def __init__(self, root_dir, augment=False):
        self.root_dir = Path(root_dir)

        self.images_dir = self.root_dir / "images"
        self.masks_dir = self.root_dir / "masks"

        self.augment = augment

        self.image_files = sorted(
            self.images_dir.glob("*.png")
        )

        if not self.image_files:
            raise RuntimeError(
                f"Hard Negatives не найдены: "
                f"{self.images_dir}"
            )

        for image_path in self.image_files:
            mask_path = (
                self.masks_dir / image_path.name
            )

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

    def __len__(self):
        return len(self.image_files)

    def augment_pair(self, image, mask):

        # Горизонтальное отражение
        if random.random() < 0.5:
            image = image.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

            mask = mask.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

        # Вертикальное отражение
        if random.random() < 0.5:
            image = image.transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            )

            mask = mask.transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            )

        # Поворот на 90, 180 или 270 градусов
        if random.random() < 0.5:
            angle = random.choice([90, 180, 270])

            image = image.rotate(angle)
            mask = mask.rotate(angle)

        # Изменение яркости
        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)

            image = ImageEnhance.Brightness(
                image
            ).enhance(factor)

        # Изменение контрастности
        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)

            image = ImageEnhance.Contrast(
                image
            ).enhance(factor)

        return image, mask

    def __getitem__(self, index):

        image_path = self.image_files[index]
        mask_path = (
            self.masks_dir / image_path.name
        )

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        with Image.open(mask_path) as source:
            mask = source.convert("L")

        if image.size != (PATCH_SIZE, PATCH_SIZE):
            raise ValueError(
                f"Неверный размер изображения: {image_path}"
            )

        if mask.size != (PATCH_SIZE, PATCH_SIZE):
            raise ValueError(
                f"Неверный размер маски: {mask_path}"
            )

        if self.augment:
            image, mask = self.augment_pair(
                image,
                mask
            )

        image_array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        mask_array = (
            np.asarray(mask, dtype=np.uint8) > 0
        ).astype(np.float32)

        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        mask_tensor = torch.from_numpy(
            mask_array[None, :, :].copy()
        )

        return image_tensor, mask_tensor


# ============================================================
# ЗАГРУЗКА МОДЕЛИ V4
# ============================================================

def load_model():

    if not CHECKPOINT_V4.exists():
        raise FileNotFoundError(
            f"Не найдена модель v4: {CHECKPOINT_V4}"
        )

    model = UNet().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_V4,
        map_location=DEVICE,
        weights_only=True
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    print("Модель v4 успешно загружена.")

    return model


# ============================================================
# СОЗДАНИЕ ОБУЧАЮЩЕГО DATASET
# ============================================================

def create_train_loader():

    normal_dataset = CorrosionDataset(
        split="train",
        augment=True
    )

    hard_dataset = HardNegativeDataset(
        root_dir=HARD_NEGATIVES_DIR,
        augment=True
    )

    combined_dataset = ConcatDataset([
        normal_dataset,
        hard_dataset
    ])

    normal_count = len(normal_dataset)
    hard_count = len(hard_dataset)

    # Каждому обычному патчу назначаем вес
    # для получения примерно 70% выборки.
    normal_weights = [
        NORMAL_WEIGHT / normal_count
    ] * normal_count

    # Hard Negatives получают вес для примерно 30%.
    hard_weights = [
        HARD_WEIGHT / hard_count
    ] * hard_count

    weights = normal_weights + hard_weights

    generator = torch.Generator()
    generator.manual_seed(SEED)

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(combined_dataset),
        replacement=True,
        generator=generator
    )

    train_loader = DataLoader(
        combined_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=True
    )

    print("\nОБУЧАЮЩИЙ DATASET")
    print("-" * 50)
    print(f"Обычные патчи: {normal_count}")
    print(f"Hard Negatives: {hard_count}")
    print(f"Всего патчей: {len(combined_dataset)}")
    print(f"Ожидаемая доля обычных: {NORMAL_WEIGHT:.0%}")
    print(f"Ожидаемая доля сложных: {HARD_WEIGHT:.0%}")

    return train_loader


# ============================================================
# СОЗДАНИЕ VALIDATION DATASET
# ============================================================

def create_validation_loader():

    validation_dataset = CorrosionDataset(
        split="validation",
        augment=False
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    print("\nВАЛИДАЦИОННЫЙ DATASET")
    print("-" * 50)
    print(f"Количество патчей: {len(validation_dataset)}")

    return validation_loader


# ============================================================
# МЕТРИКИ
# ============================================================

def calculate_metrics(predictions, targets):

    predictions = predictions.bool()
    targets = targets.bool()

    tp = (predictions & targets).sum().item()
    fp = (predictions & ~targets).sum().item()
    fn = (~predictions & targets).sum().item()

    dice = (
        2 * tp + 1e-7
    ) / (
        2 * tp + fp + fn + 1e-7
    )

    iou = (
        tp + 1e-7
    ) / (
        tp + fp + fn + 1e-7
    )

    precision = (
        tp + 1e-7
    ) / (
        tp + fp + 1e-7
    )

    recall = (
        tp + 1e-7
    ) / (
        tp + fn + 1e-7
    )

    return dice, iou, precision, recall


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

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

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
# ВАЛИДАЦИЯ
# ============================================================

@torch.inference_mode()
def validate(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0

    total_tp = 0
    total_fp = 0
    total_fn = 0

    for images, masks in loader:

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        logits = model(images)

        loss = criterion(
            logits,
            masks
        )

        total_loss += loss.item()

        probabilities = torch.sigmoid(logits)

        predictions = (
            probabilities >= THRESHOLD
        )

        targets = masks.bool()

        total_tp += (
            predictions & targets
        ).sum().item()

        total_fp += (
            predictions & ~targets
        ).sum().item()

        total_fn += (
            ~predictions & targets
        ).sum().item()

    dice = (
        2 * total_tp + 1e-7
    ) / (
        2 * total_tp + total_fp + total_fn + 1e-7
    )

    iou = (
        total_tp + 1e-7
    ) / (
        total_tp + total_fp + total_fn + 1e-7
    )

    precision = (
        total_tp + 1e-7
    ) / (
        total_tp + total_fp + 1e-7
    )

    recall = (
        total_tp + 1e-7
    ) / (
        total_tp + total_fn + 1e-7
    )

    return {
        "loss": total_loss / len(loader),
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall
    }


# ============================================================
# СОХРАНЕНИЕ CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    metrics
):

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": metrics["loss"],
            "val_dice": metrics["dice"],
            "val_iou": metrics["iou"],
            "val_precision": metrics["precision"],
            "val_recall": metrics["recall"],
            "threshold": THRESHOLD
        },
        path
    )


# ============================================================
# СОХРАНЕНИЕ ИСТОРИИ
# ============================================================

def save_history(history):

    HISTORY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_dice",
        "val_iou",
        "val_precision",
        "val_recall"
    ]

    with open(
        HISTORY_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(history)


# ============================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():

    set_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    HISTORY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("ОБУЧЕНИЕ U-NET V5")
    print("=" * 60)

    print(f"Устройство: {DEVICE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Максимум эпох: {EPOCHS}")
    print(f"Порог: {THRESHOLD}")

    # Загрузка данных
    train_loader = create_train_loader()

    validation_loader = create_validation_loader()

    # Загрузка модели v4
    model = load_model()

    # Функция потерь
    criterion = create_focal_tversky_b()

    # Оптимизатор
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_dice = -1.0
    epochs_without_improvement = 0

    history = []

    # Цикл обучения
    for epoch in range(1, EPOCHS + 1):

        print("\n" + "=" * 60)
        print(f"ЭПОХА {epoch}/{EPOCHS}")
        print("=" * 60)

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        metrics = validate(
            model,
            validation_loader,
            criterion
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {metrics['loss']:.4f}")
        print(f"Val Dice: {metrics['dice']:.4f}")
        print(f"Val IoU: {metrics['iou']:.4f}")
        print(
            f"Val Precision: "
            f"{metrics['precision']:.4f}"
        )
        print(
            f"Val Recall: "
            f"{metrics['recall']:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": metrics["loss"],
            "val_dice": metrics["dice"],
            "val_iou": metrics["iou"],
            "val_precision": metrics["precision"],
            "val_recall": metrics["recall"]
        })

        save_history(history)

        # Сохраняем последнюю версию
        save_checkpoint(
            LAST_CHECKPOINT,
            model,
            optimizer,
            epoch,
            metrics
        )

        # Проверка улучшения
        if metrics["dice"] > best_dice:

            best_dice = metrics["dice"]

            epochs_without_improvement = 0

            save_checkpoint(
                BEST_CHECKPOINT,
                model,
                optimizer,
                epoch,
                metrics
            )

            print("\nЛучшая модель сохранена!")

        else:

            epochs_without_improvement += 1

            print(
                "\nНет улучшения: "
                f"{epochs_without_improvement}/{PATIENCE}"
            )

        # Early Stopping
        if epochs_without_improvement >= PATIENCE:

            print("\nEarly Stopping: обучение остановлено.")

            break

    print("\n" + "=" * 60)
    print("ОБУЧЕНИЕ V5 ЗАВЕРШЕНО")
    print("=" * 60)

    print(f"Лучший Validation Dice: {best_dice:.4f}")
    print(f"Лучшая модель: {BEST_CHECKPOINT}")
    print(f"Последняя модель: {LAST_CHECKPOINT}")
    print(f"История обучения: {HISTORY_FILE}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
