
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset

from src.datasets.dataset import CorrosionDataset
from src.models.unet import UNet


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_unet.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "reports"

BATCH_SIZE = 1
THRESHOLD = 0.5

# Сколько фрагментов показать
SPLIT = "validation"
NUM_POSITIVE = 3
NUM_NEGATIVE = 3
NUM_SAMPLES = 6


def create_error_overlay(image, true_mask, pred_mask):
    """
    Создаёт наложение карты ошибок на фотографию.

    Зелёный — TP
    Красный — FP
    Синий — FN
    """

    overlay = image.copy()

    tp = (true_mask == 1) & (pred_mask == 1)
    fp = (true_mask == 0) & (pred_mask == 1)
    fn = (true_mask == 1) & (pred_mask == 0)

    colors = np.zeros_like(image)

    colors[tp] = [0.0, 1.0, 0.0]
    colors[fp] = [1.0, 0.0, 0.0]
    colors[fn] = [0.0, 0.3, 1.0]

    # Накладываем цветную карту на оригинал
    overlay = np.where(
        (tp | fp | fn)[..., None],
        0.5 * overlay + 0.5 * colors,
        overlay
    )

    return np.clip(overlay, 0, 1)






def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Устройство:", device)

    # Загружаем validation-датасет
    dataset = CorrosionDataset(SPLIT)

    # Определяем процент коррозии в каждом фрагменте
    mask_percentages = []

    for i in range(len(dataset)):
        _, mask = dataset[i]
        percentage = mask.mean().item() * 100
        mask_percentages.append(percentage)

    # Разделяем фрагменты на две группы
    positive_indices = [
        i for i, p in enumerate(mask_percentages)
        if p > 0
    ]

    negative_indices = [
        i for i, p in enumerate(mask_percentages)
        if p == 0
    ]

    # Сортируем положительные примеры по доле коррозии
    positive_indices.sort(
        key=lambda i: mask_percentages[i]
    )

    # Выбираем примеры с разной долей коррозии
    def select_indices(indices, count):
        if len(indices) == 0:
            return []

        positions = np.linspace(
            0,
            len(indices) - 1,
            min(count, len(indices)),
            dtype=int
        )

        return [indices[i] for i in positions]


    selected_positive = select_indices(
        positive_indices,
        NUM_POSITIVE
    )

    selected_negative = select_indices(
        negative_indices,
        NUM_NEGATIVE
    )

    indices = selected_positive + selected_negative

    if not indices:
        raise RuntimeError("Не удалось выбрать фрагменты")

    print("Выбранные фрагменты:")
    for idx in indices:
        print(
            f"Индекс: {idx}, "
            f"коррозия: {mask_percentages[idx]:.2f}%"
        )

    selected_dataset = Subset(dataset, indices)

    loader = DataLoader(
        selected_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0
    )    
    # Выбираем фрагменты из разных частей выборки
    indices = np.linspace(
        0,
        len(dataset) - 1,
        min(NUM_SAMPLES, len(dataset)),
        dtype=int
    )

    selected_dataset = Subset(dataset, indices)

    loader = DataLoader(
        selected_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Загружаем модель
    model = UNet().to(device)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    # Создаём область для графиков
    fig, axes = plt.subplots(
        len(indices),
        4,
        figsize=(18, 5 * len(indices))
    )

    if len(indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    with torch.no_grad():

        for i, (images, masks) in enumerate(loader):

            images = images.to(device)

            # Получаем предсказание модели
            logits = model(images)

            probabilities = torch.sigmoid(logits)

            predictions = (
                probabilities >= THRESHOLD
            ).float()

            # Переводим данные в NumPy
            image = (
                images[0]
                .cpu()
                .permute(1, 2, 0)
                .numpy()
            )

            true_mask = (
                masks[0, 0]
                .cpu()
                .numpy()
                .astype(np.uint8)
            )

            pred_mask = (
                predictions[0, 0]
                .cpu()
                .numpy()
                .astype(np.uint8)
            )

            # Процент коррозии
            true_percentage = true_mask.mean() * 100
            pred_percentage = pred_mask.mean() * 100

            # Создаём карту ошибок
            error_overlay = create_error_overlay(
                image,
                true_mask,
                pred_mask
            )

            # Выводим изображения
            axes[i, 0].imshow(image)
            axes[i, 0].set_title("Оригинал")

            axes[i, 1].imshow(
                true_mask,
                cmap="gray",
                vmin=0,
                vmax=1
            )
            axes[i, 1].set_title(
                f"Ground Truth\nКоррозия: {true_percentage:.2f}%"
            )

            axes[i, 2].imshow(
                pred_mask,
                cmap="gray",
                vmin=0,
                vmax=1
            )
            axes[i, 2].set_title(
                f"Prediction\nКоррозия: {pred_percentage:.2f}%"
            )

            axes[i, 3].imshow(error_overlay)
            axes[i, 3].set_title("Карта ошибок")

            for j in range(4):
                axes[i, j].axis("off")

            print(
                f"Фрагмент {i + 1}: "
                f"Эталон = {true_percentage:.2f}%, "
                f"Модель = {pred_percentage:.2f}%"
            )

    plt.tight_layout()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "predictions_validation.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print("\nВизуализация сохранена:")
    print(output_path)

    plt.show()


if __name__ == "__main__":
    main()
