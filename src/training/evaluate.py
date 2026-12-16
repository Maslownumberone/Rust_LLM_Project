
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets.dataset import CorrosionDataset
from src.models.unet import UNet
from src.models.losses import CombinedLoss


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "checkpoints" / "best_unet.pth"

BATCH_SIZE = 2
THRESHOLD = 0.5


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Устройство:", device)

    # Загружаем тестовую выборку
    test_dataset = CorrosionDataset("test")

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    # Создаём модель и загружаем обученные веса
    model = UNet().to(device)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}"
        )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    criterion = CombinedLoss()

    # Счётчики для метрик
    total_loss = 0.0

    tp = 0
    fp = 0
    fn = 0
    tn = 0

    with torch.no_grad():

        for images, masks in test_loader:

            images = images.to(device)
            masks = masks.to(device)

            # Предсказание модели
            logits = model(images)

            # Вычисление Loss
            loss = criterion(logits, masks)
            total_loss += loss.item()

            # Получаем вероятности
            probabilities = torch.sigmoid(logits)

            # Преобразуем вероятности в бинарную маску
            predictions = (
                probabilities >= THRESHOLD
            ).float()

            # Подсчитываем совпадения и ошибки
            tp += ((predictions == 1) & (masks == 1)).sum().item()
            fp += ((predictions == 1) & (masks == 0)).sum().item()
            fn += ((predictions == 0) & (masks == 1)).sum().item()
            tn += ((predictions == 0) & (masks == 0)).sum().item()

    # Рассчитываем метрики
    epsilon = 1e-7

    dice = (
        2 * tp
    ) / (
        2 * tp + fp + fn + epsilon
    )

    iou = tp / (
        tp + fp + fn + epsilon
    )

    precision = tp / (
        tp + fp + epsilon
    )

    recall = tp / (
        tp + fn + epsilon
    )

    accuracy = (
        tp + tn
    ) / (
        tp + tn + fp + fn + epsilon
    )

    test_loss = total_loss / len(test_loader)

    print("\nРЕЗУЛЬТАТЫ ОЦЕНКИ МОДЕЛИ")
    print("--------------------------------")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Dice:      {dice:.4f}")
    print(f"IoU:       {iou:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"Accuracy:  {accuracy:.4f}")
    print("--------------------------------")

    print("Количество пикселей:")
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TN: {tn}")


if __name__ == "__main__":
    main()
