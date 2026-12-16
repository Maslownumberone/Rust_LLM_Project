
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image

from src.models.unet import UNet


# ============================================================
# НАСТРОЙКИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
    / "validation"
)

PATCH_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validation"
    / "images"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_unet_v2.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "visual_analysis_threshold_060"
)

SOURCE_IDS = ["10", "11", "12", "13"]

THRESHOLD = 0.60

PATCH_SIZE = 512
IMAGE_SIZE = 2048

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================

def load_model():

    model = UNet().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


# ============================================================
# ЗАГРУЗКА ИСХОДНОГО ИЗОБРАЖЕНИЯ
# ============================================================

def load_original_image(source_id):

    image_path = DATA_ROOT / "images" / f"{source_id}.jpg"

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    with Image.open(image_path) as image:
        return np.array(image.convert("RGB"))


# ============================================================
# ЗАГРУЗКА ЭТАЛОННОЙ МАСКИ
# ============================================================

def load_true_mask(source_id):

    mask_path = DATA_ROOT / "masks" / f"{source_id}.png"

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    with Image.open(mask_path) as image:
        mask = np.array(image.convert("RGB"))

    true_mask = np.all(
        mask == [61, 245, 61],
        axis=2
    ).astype(np.uint8)

    return true_mask


# ============================================================
# ПРЕДСКАЗАНИЕ МОДЕЛИ
# ============================================================

def predict_image(model, source_id):

    probabilities_map = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32
    )

    for patch_index in range(16):

        patch_name = f"{source_id}_{patch_index:02d}.png"

        patch_path = PATCH_ROOT / patch_name

        if not patch_path.exists():
            raise FileNotFoundError(patch_path)

        with Image.open(patch_path) as image:
            image_array = np.array(
                image.convert("RGB")
            ).astype(np.float32) / 255.0

        tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        ).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            probabilities = torch.sigmoid(
                model(tensor)
            )

        probabilities = (
            probabilities[0, 0]
            .cpu()
            .numpy()
        )

        row = patch_index // 4
        col = patch_index % 4

        y = row * PATCH_SIZE
        x = col * PATCH_SIZE

        probabilities_map[
            y:y + PATCH_SIZE,
            x:x + PATCH_SIZE
        ] = probabilities

    return probabilities_map


# ============================================================
# РАСЧЁТ МЕТРИК
# ============================================================

def calculate_metrics(true_mask, pred_mask):

    tp = np.sum(
        (true_mask == 1) & (pred_mask == 1)
    )

    fp = np.sum(
        (true_mask == 0) & (pred_mask == 1)
    )

    fn = np.sum(
        (true_mask == 1) & (pred_mask == 0)
    )

    eps = 1e-7

    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    return dice, iou, precision, recall, tp, fp, fn


# ============================================================
# СОЗДАНИЕ КАРТЫ ОШИБОК
# ============================================================

def create_error_map(true_mask, pred_mask):

    error_map = np.zeros(
        (*true_mask.shape, 3),
        dtype=np.float32
    )

    # TP — зелёный
    tp = (true_mask == 1) & (pred_mask == 1)
    error_map[tp] = [0.0, 1.0, 0.0]

    # FP — красный
    fp = (true_mask == 0) & (pred_mask == 1)
    error_map[fp] = [1.0, 0.0, 0.0]

    # FN — синий
    fn = (true_mask == 1) & (pred_mask == 0)
    error_map[fn] = [0.0, 0.3, 1.0]

    return error_map


# ============================================================
# ВИЗУАЛИЗАЦИЯ ОДНОЙ ФОТОГРАФИИ
# ============================================================

def visualize_image(model, source_id):

    print(f"\nОбрабатываем фотографию {source_id}")

    original = load_original_image(source_id)
    true_mask = load_true_mask(source_id)

    probabilities = predict_image(
        model,
        source_id
    )

    pred_mask = (
        probabilities >= THRESHOLD
    ).astype(np.uint8)

    dice, iou, precision, recall, tp, fp, fn = (
        calculate_metrics(true_mask, pred_mask)
    )

    true_percent = true_mask.mean() * 100
    pred_percent = pred_mask.mean() * 100

    percentage_difference = pred_percent - true_percent

    error_map = create_error_map(
        true_mask,
        pred_mask
    )

    # --------------------------------------------------------
    # Создание визуализации
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 13)
    )

    fig.suptitle(
        f"Фотография {source_id} | U-Net v2 | "
        f"Threshold = {THRESHOLD}",
        fontsize=17,
        fontweight="bold"
    )

    # Исходное изображение
    axes[0, 0].imshow(original)
    axes[0, 0].set_title(
        "1. Исходная фотография"
    )

    # Эталонная маска поверх изображения
    axes[0, 1].imshow(original)
    axes[0, 1].imshow(
        true_mask,
        cmap="Greens",
        alpha=0.55,
        vmin=0,
        vmax=1
    )
    axes[0, 1].set_title(
        "2. Эталонная коррозия"
    )

    # Предсказание модели
    axes[1, 0].imshow(original)
    axes[1, 0].imshow(
        pred_mask,
        cmap="Reds",
        alpha=0.55,
        vmin=0,
        vmax=1
    )
    axes[1, 0].set_title(
        "3. Предсказание U-Net"
    )

    # Карта ошибок
    axes[1, 1].imshow(error_map)
    axes[1, 1].set_title(
        "4. Карта ошибок: TP / FP / FN"
    )

    for ax in axes.flat:
        ax.axis("off")

    # Легенда
    legend = (
        "Зелёный — TP: коррозия найдена правильно\n"
        "Красный — FP: ложное обнаружение\n"
        "Синий — FN: пропущенная коррозия"
    )

    fig.text(
        0.5,
        0.035,
        legend,
        ha="center",
        fontsize=11
    )

    metrics_text = (
        f"Dice: {dice:.4f} | "
        f"IoU: {iou:.4f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f}\n"
        f"Эталон: {true_percent:.2f}% | "
        f"Модель: {pred_percent:.2f}% | "
        f"Разница: {percentage_difference:+.2f} п.п.\n"
        f"TP: {tp:,} | FP: {fp:,} | FN: {fn:,}"
    )

    fig.text(
        0.5,
        0.005,
        metrics_text,
        ha="center",
        fontsize=10
    )

    plt.tight_layout(
        rect=[0, 0.09, 1, 0.94]
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR
        / f"analysis_{source_id}_threshold_060.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Dice: {dice:.4f}")
    print(f"IoU: {iou:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")

    print(
        f"Эталон: {true_percent:.2f}% | "
        f"Модель: {pred_percent:.2f}%"
    )

    print(f"Сохранено: {output_path}")


# ============================================================
# ЗАПУСК
# ============================================================

def main():

    print(f"Устройство: {DEVICE}")
    print(f"Порог: {THRESHOLD}")
    print(f"Фотографии: {SOURCE_IDS}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = load_model()

    for source_id in SOURCE_IDS:
        visualize_image(
            model,
            source_id
        )

    print("\nАнализ завершён.")
    print(f"Результаты находятся в: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
