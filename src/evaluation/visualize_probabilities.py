
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from src.models.unet_resnet34 import UNetResNet34

from src.evaluation.evaluate_resnet34 import (
    PROJECT_ROOT,
    IMAGE_DIR,
    MASK_DIR,
    CHECKPOINT_PATH,
    load_image,
    load_mask,
    predict_full_image,
)


# ============================================================
# НАСТРОЙКИ
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

THRESHOLD = 0.55

# Начинаем с двух самых проблемных изображений
IMAGE_IDS = ["12", "13"]

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "probability_analysis"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================

def load_model():

    print(f"Устройство: {DEVICE}")
    print("Загрузка ResNet34...")

    model = UNetResNet34(pretrained=False).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    # Поддерживаем распространённые форматы checkpoint
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.eval()

    print("Модель успешно загружена.")

    return model


# ============================================================
# ПОИСК ИЗОБРАЖЕНИЯ И МАСКИ
# ============================================================

def find_file(directory, image_id, extensions):

    for extension in extensions:
        path = directory / f"{image_id}{extension}"

        if path.exists():
            return path

    raise FileNotFoundError(
        f"Не найден файл {image_id} в {directory}"
    )


# ============================================================
# СОЗДАНИЕ ВИЗУАЛИЗАЦИИ
# ============================================================

def visualize(model, image_id):

    print(f"\nОбработка изображения {image_id}...")

    image_path = find_file(
        IMAGE_DIR,
        image_id,
        [".jpg", ".jpeg", ".png"]
    )

    mask_path = find_file(
        MASK_DIR,
        image_id,
        [".png", ".jpg", ".jpeg"]
    )

    # Загружаем исходное изображение и маску
    image = load_image(image_path)
    ground_truth = load_mask(mask_path)

    # Предсказание модели.
    # Функция выполняет разбиение изображения на патчи
    # и нормализацию ImageNet, как при оценке модели.
    probability = predict_full_image(
        model,
        image,
        DEVICE
    )

    probability = np.asarray(probability).squeeze()

    ground_truth = np.asarray(ground_truth).squeeze() > 0

    prediction = probability >= THRESHOLD

    if probability.shape != ground_truth.shape:
        raise ValueError(
            f"Размеры не совпадают: probability={probability.shape}, "
            f"mask={ground_truth.shape}"
        )

    # Карта ошибок
    tp = prediction & ground_truth
    fp = prediction & ~ground_truth
    fn = ~prediction & ground_truth

    error_map = np.zeros(
        (*ground_truth.shape, 3),
        dtype=np.uint8
    )

    error_map[tp] = [0, 220, 0]       # TP — зелёный
    error_map[fp] = [255, 0, 0]       # FP — красный
    error_map[fn] = [0, 100, 255]     # FN — синий

    # Доля пикселей по категориям
    total = ground_truth.size

    print(f"Размер: {ground_truth.shape}")
    print(f"Порог: {THRESHOLD}")
    print(f"TP: {tp.sum():,}")
    print(f"FP: {fp.sum():,}")
    print(f"FN: {fn.sum():,}")
    print(f"FP доля от изображения: {fp.sum() / total:.2%}")
    print(f"FN доля от изображения: {fn.sum() / total:.2%}")

    # ========================================================
    # ВИЗУАЛИЗАЦИЯ
    # ========================================================

    fig, axes = plt.subplots(
        2, 3,
        figsize=(20, 12)
    )

    fig.suptitle(
        f"ResNet34 — Probability Analysis — Image {image_id}",
        fontsize=17
    )

    # 1. Исходное изображение
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original image")

    # 2. Ground Truth
    axes[0, 1].imshow(ground_truth, cmap="gray")
    axes[0, 1].set_title("Ground Truth")

    # 3. Карта вероятностей
    heatmap = axes[0, 2].imshow(
        probability,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[0, 2].set_title("Probability map")

    fig.colorbar(
        heatmap,
        ax=axes[0, 2],
        fraction=0.046,
        pad=0.04
    )

    # 4. Предсказанная маска
    axes[1, 0].imshow(prediction, cmap="gray")
    axes[1, 0].set_title(
        f"Prediction (threshold={THRESHOLD})"
    )

    # 5. Ошибки
    axes[1, 1].imshow(error_map)
    axes[1, 1].set_title(
        "Error map: TP green / FP red / FN blue"
    )

    # 6. Вероятности на фоне оригинального изображения
    axes[1, 2].imshow(image)
    axes[1, 2].imshow(
        probability,
        cmap="jet",
        alpha=0.45,
        vmin=0,
        vmax=1
    )
    axes[1, 2].set_title("Probability overlay")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{image_id}_probability.png"

    plt.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Сохранено: {output_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    model = load_model()

    for image_id in IMAGE_IDS:
        visualize(model, image_id)

    print("\nАнализ завершён.")
    print(f"Результаты: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
