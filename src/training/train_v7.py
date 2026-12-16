
from pathlib import Path
import csv
import random

import numpy as np
import torch

from torch.utils.data import (
    DataLoader,
    ConcatDataset,
    WeightedRandomSampler,
    Subset,
)

from src.models.unet import UNet
from src.models.losses_v2 import create_focal_tversky_b

from src.datasets.dataset import CorrosionDataset
from src.datasets.hard_examples_dataset_v6 import HardExamplesDataset


# ============================================================
# ПУТИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

HARD_EXAMPLES_DIR = (
    PROJECT_ROOT
    / "results"
    / "hard_examples_v6_refined"
)

CHECKPOINT_V4 = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_unet_v4.pth"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "training_v7"
)

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_unet_v7.pth"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last_unet_v7.pth"

HISTORY_FILE = OUTPUT_DIR / "history_v7.csv"


# ============================================================
# ПАРАМЕТРЫ ОБУЧЕНИЯ
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 15
BATCH_SIZE = 4
LEARNING_RATE = 0.000005
PATIENCE = 4

THRESHOLD = 0.8

SEED = 42


# ============================================================
# БАЛАНС ОБУЧАЮЩЕЙ ВЫБОРКИ V7
# ============================================================

CATEGORY_WEIGHTS = {
    "normal": 0.50,
    "hard_negatives": 0.20,
    "hard_positives": 0.20,
    "mixed": 0.10,
}


# ============================================================
# SEED
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# СОЗДАНИЕ TRAIN LOADER
# ============================================================

def create_train_loader():

    normal_dataset = CorrosionDataset(
        split="train",
        augment=True
    )

    hard_dataset = HardExamplesDataset(
        root_dir=HARD_EXAMPLES_DIR,
        augment=True
    )

    datasets = {
        "normal": normal_dataset,
    }

    # Разделяем сложные примеры по категориям.
    for category in (
        "hard_negatives",
        "hard_positives",
        "mixed",
    ):

        indices = [
            i
            for i, sample in enumerate(hard_dataset.samples)
            if sample["category"] == category
        ]

        if not indices:
            raise RuntimeError(
                f"Категория {category} пуста."
            )

        datasets[category] = Subset(
            hard_dataset,
            indices
        )

    # Проверяем, что веса образуют 100%.
    weight_sum = sum(CATEGORY_WEIGHTS.values())

    if not np.isclose(weight_sum, 1.0):
        raise ValueError(
            f"Сумма весов должна быть 1.0, получено {weight_sum}"
        )

    # Объединяем наборы.
    combined_dataset = ConcatDataset([
        datasets["normal"],
        datasets["hard_negatives"],
        datasets["hard_positives"],
        datasets["mixed"],
    ])

    # Назначаем вес каждому элементу.
    sample_weights = []

    for category, dataset in datasets.items():

        category_weight = CATEGORY_WEIGHTS[category]

        element_weight = (
            category_weight / len(dataset)
        )

        sample_weights.extend(
            [element_weight] * len(dataset)
        )

    if len(sample_weights) != len(combined_dataset):
        raise RuntimeError(
            "Количество весов не совпадает с размером Dataset."
        )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(combined_dataset),
        replacement=True,
        generator=generator,
    )

    train_loader = DataLoader(
        combined_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=True,
    )

    print("\nОБУЧАЮЩАЯ ВЫБОРКА V7")
    print("=" * 55)

    for category, dataset in datasets.items():

        print(
            f"{category}: {len(dataset)} патчей, "
            f"доля {CATEGORY_WEIGHTS[category]:.0%}"
        )

    print(f"Всего патчей: {len(combined_dataset)}")
    print(f"Количество батчей: {len(train_loader)}")
    print(f"Размер батча: {BATCH_SIZE}")

    return train_loader


# ============================================================
# VALIDATION LOADER
# ============================================================

def create_validation_loader():

    validation_dataset = CorrosionDataset(
        split="validation",
        augment=False
    )

    return DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )


# ============================================================
# ЗАГРУЗКА МОДЕЛИ V4
# ============================================================

def load_model():

    if not CHECKPOINT_V4.exists():
        raise FileNotFoundError(CHECKPOINT_V4)

    model = UNet().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_V4,
        map_location=DEVICE,
        weights_only=True,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    print("\nМодель V4 загружена.")
    print("V7 начинает обучение с весов V4.")

    return model


# ============================================================
# МЕТРИКИ
# ============================================================

def calculate_metrics(tp, fp, fn):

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

def train_one_epoch(model, loader, criterion, optimizer):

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

        loss = criterion(logits, masks)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# ============================================================
# VALIDATION
# ============================================================

@torch.inference_mode()
def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0

    total_tp = 0
    total_fp = 0
    total_fn = 0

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

        loss = criterion(logits, masks)

        total_loss += loss.item()

        predictions = (
            torch.sigmoid(logits) >= THRESHOLD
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

    dice, iou, precision, recall = calculate_metrics(
        total_tp,
        total_fp,
        total_fn
    )

    return {
        "loss": total_loss / len(loader),
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
    }


# ============================================================
# СОХРАНЕНИЕ CHECKPOINT
# ============================================================

def save_checkpoint(path, model, optimizer, epoch, metrics):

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

            "threshold": THRESHOLD,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "category_weights": CATEGORY_WEIGHTS,
            "seed": SEED,

            "source_checkpoint": str(CHECKPOINT_V4),
        },
        path
    )


# ============================================================
# СОХРАНЕНИЕ ИСТОРИИ
# ============================================================

def save_history(history):

    OUTPUT_DIR.mkdir(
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
        "val_recall",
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
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("ОБУЧЕНИЕ U-NET V7")
    print("=" * 60)

    print(f"Устройство: {DEVICE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Максимум эпох: {EPOCHS}")
    print(f"Порог: {THRESHOLD}")

    print("\nБаланс обучающей выборки:")

    for category, weight in CATEGORY_WEIGHTS.items():
        print(f"{category}: {weight:.0%}")

    train_loader = create_train_loader()

    validation_loader = create_validation_loader()

    model = load_model()

    criterion = create_focal_tversky_b()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_dice = -1.0

    epochs_without_improvement = 0

    history = []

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
        print(f"Val Precision: {metrics['precision']:.4f}")
        print(f"Val Recall: {metrics['recall']:.4f}")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": metrics["loss"],
            "val_dice": metrics["dice"],
            "val_iou": metrics["iou"],
            "val_precision": metrics["precision"],
            "val_recall": metrics["recall"],
        })

        save_history(history)

        # Последняя модель.
        save_checkpoint(
            LAST_CHECKPOINT,
            model,
            optimizer,
            epoch,
            metrics
        )

        # Лучшая модель.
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

            print("\nЛучшая модель V7 сохранена.")

        else:

            epochs_without_improvement += 1

            print(
                f"\nБез улучшения: "
                f"{epochs_without_improvement}/{PATIENCE}"
            )

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly Stopping.")
            break

    print("\n" + "=" * 60)
    print("ОБУЧЕНИЕ V7 ЗАВЕРШЕНО")
    print("=" * 60)

    print(f"Лучший Validation Dice: {best_dice:.4f}")

    print(f"Best checkpoint: {BEST_CHECKPOINT}")
    print(f"Last checkpoint: {LAST_CHECKPOINT}")
    print(f"History: {HISTORY_FILE}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
