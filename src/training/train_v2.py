
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets.dataset import CorrosionDataset
from src.models.unet import UNet
from src.models.losses import CombinedLoss


# --------------------------------------------------
# НАСТРОЙКИ
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
MODEL_PATH = CHECKPOINT_DIR / "best_unet_v2.pth"

BATCH_SIZE = 2
EPOCHS = 20
LEARNING_RATE = 0.0001

PATIENCE = 6
SEED = 42


# --------------------------------------------------
# ФИКСАЦИЯ СЛУЧАЙНОСТИ
# --------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# ОБУЧЕНИЕ ОДНОЙ ЭПОХИ
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0.0

    for images, masks in loader:

        images = images.to(device)
        masks = masks.to(device)

        # Обнуляем предыдущие градиенты
        optimizer.zero_grad(set_to_none=True)

        # Прямой проход
        logits = model(images)

        # Вычисляем ошибку
        loss = criterion(logits, masks)

        # Обратное распространение ошибки
        loss.backward()

        # Обновляем веса модели
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# --------------------------------------------------
# ПРОВЕРКА НА VALIDATION
# --------------------------------------------------

def validate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0

    with torch.no_grad():

        for images, masks in loader:

            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)

            loss = criterion(logits, masks)

            total_loss += loss.item()

    return total_loss / len(loader)


# --------------------------------------------------
# ОСНОВНАЯ ФУНКЦИЯ
# --------------------------------------------------

def main():

    set_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Устройство:", device)

    if device.type == "cuda":
        print("Видеокарта:", torch.cuda.get_device_name(0))

    # Создаём папку для моделей
    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Загружаем выборки
    train_dataset = CorrosionDataset(
        "train",
        augment=True
    )

    val_dataset = CorrosionDataset(
        "validation",
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    print("\nКоличество обучающих фрагментов:", len(train_dataset))
    print("Количество проверочных фрагментов:", len(val_dataset))

    # Создаём новую модель
    model = UNet().to(device)

    criterion = CombinedLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    history = []

    print("\nНАЧАЛО ОБУЧЕНИЯ U-NET V2")
    print("=" * 60)

    for epoch in range(EPOCHS):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss = validate(
            model,
            val_loader,
            criterion,
            device
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        print(
            f"Эпоха [{epoch + 1}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f}"
        )

        # Сохраняем лучшую модель
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            epochs_without_improvement = 0

            print("Сохранена новая лучшая модель")

        else:

            epochs_without_improvement += 1

        # Ранняя остановка
        if epochs_without_improvement >= PATIENCE:

            print(
                "\nОбучение остановлено: "
                "Validation Loss не улучшается."
            )

            break

    print("\nОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 60)

    print(f"Лучшая Val Loss: {best_val_loss:.4f}")
    print("Модель сохранена:", MODEL_PATH)

    # Сохраняем историю обучения
    history_path = (
        PROJECT_ROOT
        / "models"
        / "checkpoints"
        / "training_history_v2.csv"
    )

    import csv

    with open(
        history_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    print("История обучения:", history_path)


if __name__ == "__main__":
    main()
