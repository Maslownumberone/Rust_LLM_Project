
from pathlib import Path
import csv
import random

import numpy as np
import torch

from torch.utils.data import DataLoader

from src.models.unet import UNet
from src.models.losses_v2 import (
    create_focal_tversky_a,
    create_focal_tversky_b
)
from src.datasets.dataset import CorrosionDataset


# ============================================================
# НАСТРОЙКИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INITIAL_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_unet_v2.pth"
)

CHECKPOINT_DIR = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
)

HISTORY_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "training_v3"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 2
LEARNING_RATE = 0.00001

EPOCHS = 15
PATIENCE = 4

THRESHOLD = 0.60
SEED = 42

EXPERIMENTS = {
    "A": {
        "name": "Focal Tversky A",
        "loss": create_focal_tversky_a,
        "checkpoint": "best_unet_v3_a.pth",
        "history": "history_v3_a.csv"
    },
    "B": {
        "name": "Focal Tversky B",
        "loss": create_focal_tversky_b,
        "checkpoint": "best_unet_v3_b.pth",
        "history": "history_v3_b.csv"
    }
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

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# ЗАГРУЗКА ДАННЫХ
# ============================================================

def create_dataloaders():

    train_dataset = CorrosionDataset(
        split="train",
        augment=True
    )

    validation_dataset = CorrosionDataset(
        split="validation",
        augment=False
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
        generator=generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    return train_loader, validation_loader


# ============================================================
# ЗАГРУЗКА НАЧАЛЬНЫХ ВЕСОВ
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

            # Считаем Dice и IoU отдельно для каждого
            # изображения, затем усредняем.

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

def save_history(history, path):

    with open(
        path,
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
# ОДИН ЭКСПЕРИМЕНТ
# ============================================================

def run_experiment(experiment_id, config):

    print("\n" + "=" * 70)
    print(f"ЭКСПЕРИМЕНТ {experiment_id}: {config['name']}")
    print("=" * 70)

    # Каждый эксперимент начинается с одинаковых условий
    set_seed(SEED)

    train_loader, validation_loader = create_dataloaders()

    model = create_model()

    criterion = config["loss"]().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    checkpoint_path = (
        CHECKPOINT_DIR / config["checkpoint"]
    )

    history_path = (
        HISTORY_DIR / config["history"]
    )

    best_dice = -1.0
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    for epoch in range(1, EPOCHS + 1):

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

        print(
            f"\nEpoch {epoch}/{EPOCHS}"
        )

        print(
            f"Train Loss: {train_loss:.4f}"
        )

        print(
            f"Validation Loss: {validation_loss:.4f}"
        )

        print(
            f"Validation Dice: {validation_dice:.4f}"
        )

        print(
            f"Validation IoU: {validation_iou:.4f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_dice": validation_dice,
            "validation_iou": validation_iou
        })

        # Сохраняем модель по лучшему Dice
        if validation_dice > best_dice:

            best_dice = validation_dice
            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            print(
                f"Сохранена лучшая модель: "
                f"{checkpoint_path.name}"
            )

        else:

            epochs_without_improvement += 1

        save_history(
            history,
            history_path
        )

        if epochs_without_improvement >= PATIENCE:

            print(
                f"\nEarly stopping: "
                f"{PATIENCE} эпох без улучшения."
            )

            break

    print("\nРезультат эксперимента:")
    print(f"Лучшая эпоха: {best_epoch}")
    print(f"Лучший Validation Dice: {best_dice:.4f}")
    print(f"Checkpoint: {checkpoint_path}")

    return {
        "experiment": experiment_id,
        "name": config["name"],
        "best_epoch": best_epoch,
        "best_dice": best_dice,
        "checkpoint": str(checkpoint_path)
    }


# ============================================================
# ЗАПУСК
# ============================================================

def main():

    if not INITIAL_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Не найдены начальные веса: {INITIAL_MODEL_PATH}"
        )

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    HISTORY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"Устройство: {DEVICE}")
    print(f"Начальные веса: {INITIAL_MODEL_PATH.name}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Порог оценки: {THRESHOLD}")

    results = []

    for experiment_id, config in EXPERIMENTS.items():

        result = run_experiment(
            experiment_id,
            config
        )

        results.append(result)

    print("\n" + "=" * 70)
    print("ИТОГИ ЭКСПЕРИМЕНТОВ")
    print("=" * 70)

    for result in results:

        print(
            f"{result['name']}: "
            f"Dice = {result['best_dice']:.4f}, "
            f"epoch = {result['best_epoch']}"
        )

    print("\nОбучение завершено.")


if __name__ == "__main__":
    main()
