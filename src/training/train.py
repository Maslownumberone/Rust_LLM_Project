
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets.dataset import CorrosionDataset
from src.models.unet import UNet
from src.models.losses import CombinedLoss


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"

BATCH_SIZE = 2
EPOCHS = 10
LEARNING_RATE = 0.0001


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        # Обнуляем предыдущие градиенты
        optimizer.zero_grad(set_to_none=True)

        # Прямой проход
        outputs = model(images)

        # Вычисление ошибки
        loss = criterion(outputs, masks)

        # Обратное распространение ошибки
        loss.backward()

        # Обновление весов
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def validate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            loss = criterion(outputs, masks)

            total_loss += loss.item()

    return total_loss / len(loader)


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Устройство:", device)

    # Создаём Dataset
    train_dataset = CorrosionDataset("train")
    val_dataset = CorrosionDataset("validation")

    # Создаём DataLoader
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

    # Создаём модель
    model = UNet().to(device)

    # Функция потерь
    criterion = CombinedLoss()

    # Оптимизатор
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Создаём папку для сохранения моделей
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    print("\nНачало обучения")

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

        print(
            f"Эпоха [{epoch + 1}/{EPOCHS}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Val Loss: {val_loss:.4f}"
        )

        # Сохраняем лучшую модель
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                CHECKPOINT_DIR / "best_unet.pth"
            )

            print("Сохранена новая лучшая модель")

    print("\nОбучение завершено")
    print(f"Лучшая Val Loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
