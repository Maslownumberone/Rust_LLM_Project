
from pathlib import Path
import csv
import random
from collections import defaultdict

import numpy as np
import torch

from torch.utils.data import DataLoader, WeightedRandomSampler

from src.models.unet import UNet
from src.models.losses_v2 import create_focal_tversky_b
from src.datasets.dataset_v8 import CorrosionDatasetV8


# ============================================================
# ПУТИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = PROJECT_ROOT / "data" / "processed_v8"
MANIFEST_PATH = DATASET_ROOT / "manifest.csv"

CHECKPOINT_V4 = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_unet_v4.pth"
)

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "training_v8"

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_unet_v8.pth"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last_unet_v8.pth"

HISTORY_FILE = OUTPUT_DIR / "history_v8.csv"


# ============================================================
# ПАРАМЕТРЫ ОБУЧЕНИЯ
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EPOCHS = 15
BATCH_SIZE = 4
LEARNING_RATE = 0.000005
PATIENCE = 5

THRESHOLD = 0.8
SEED = 42

# Вероятностная масса источников
SOURCE_WEIGHTS = {
    "ostrava": 0.50,
    "virginia": 0.50,
}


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
# ВЕСА ДЛЯ БАЛАНСИРОВКИ
# ============================================================

def create_sample_weights(dataset):

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    # Читаем manifest.
    with open(
        MANIFEST_PATH,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    rows = [
        row for row in rows
        if row["split"] == "train"
    ]

    # Проверяем соответствие количества записей Dataset.
    if len(rows) != len(dataset):
        raise RuntimeError(
            f"Количество строк manifest ({len(rows)}) "
            f"не совпадает с Dataset ({len(dataset)})."
        )

    # Считаем количество исходных изображений
    # в каждом источнике.
    source_images = defaultdict(set)

    # Считаем количество патчей каждого изображения.
    image_patch_counts = defaultdict(int)

    for row in rows:

        source = row["source"]
        image_name = row["original_image"]

        source_images[source].add(image_name)

        image_key = (source, image_name)
        image_patch_counts[image_key] += 1

    # Проверяем источники.
    if set(source_images.keys()) != set(SOURCE_WEIGHTS.keys()):
        raise RuntimeError(
            f"Неожиданные источники: {list(source_images.keys())}"
        )

    weights = []

    for row in rows:

        source = row["source"]
        image_name = row["original_image"]

        number_of_images = len(source_images[source])

        number_of_patches = image_patch_counts[
            (source, image_name)
        ]

        source_weight = SOURCE_WEIGHTS[source]

        # Равный вес источникам и исходным фотографиям.
        patch_weight = (
            source_weight
            / number_of_images
            / number_of_patches
        )

        weights.append(patch_weight)

    weights = torch.as_tensor(
        weights,
        dtype=torch.double
    )

    if len(weights) != len(dataset):
        raise RuntimeError("Ошибка формирования весов.")

    if not torch.isfinite(weights).all():
        raise RuntimeError("Веса содержат NaN или Inf.")

    if (weights <= 0).any():
        raise RuntimeError("Обнаружены неположительные веса.")

    print("\nБАЛАНСИРОВКА V8")
    print("=" * 55)

    for source in SOURCE_WEIGHTS:

        print(
            f"{source}: "
            f"{len(source_images[source])} исходных изображений, "
            f"вероятностная масса {SOURCE_WEIGHTS[source]:.0%}"
        )

    print(f"Всего патчей: {len(dataset)}")

    return weights


# ============================================================
# TRAIN LOADER
# ============================================================

def create_train_loader():

    train_dataset = CorrosionDatasetV8(
        split="train",
        augment=True
    )

    weights = create_sample_weights(train_dataset)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=len(train_dataset),
        replacement=True,
        generator=generator
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=True
    )

    print(f"Количество батчей: {len(train_loader)}")

    return train_loader


# ============================================================
# VALIDATION LOADER
# ============================================================

def create_validation_loader():

    validation_dataset = CorrosionDatasetV8(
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

    print("\nVALIDATION")
    print("=" * 55)
    print(f"Количество патчей: {len(validation_dataset)}")

    return validation_loader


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

    print("\nМодель V4 загружена.")
    print("V8 начинает обучение с весов V4.")

    return model


# ============================================================
# МЕТРИКИ
# ============================================================

def calculate_metrics(tp, fp, fn):

    eps = 1e-7

    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)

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
            "source_weights": SOURCE_WEIGHTS,
            "seed": SEED,

            "source_checkpoint": str(CHECKPOINT_V4),
            "dataset": "Ostrava + Virginia Tech",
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

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Не найден manifest: {MANIFEST_PATH}"
        )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("ОБУЧЕНИЕ U-NET V8")
    print("=" * 60)

    print(f"Устройство: {DEVICE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Максимум эпох: {EPOCHS}")
    print(f"Порог: {THRESHOLD}")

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

        save_checkpoint(
            LAST_CHECKPOINT,
            model,
            optimizer,
            epoch,
            metrics
        )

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

            print("\nЛучшая модель V8 сохранена.")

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
    print("ОБУЧЕНИЕ V8 ЗАВЕРШЕНО")
    print("=" * 60)

    print(f"Лучший Validation Dice: {best_dice:.4f}")
    print(f"Best checkpoint: {BEST_CHECKPOINT}")
    print(f"Last checkpoint: {LAST_CHECKPOINT}")
    print(f"History: {HISTORY_FILE}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
