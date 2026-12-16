
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from matplotlib.colors import ListedColormap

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
    / "probability_analysis"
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
# ПРЕДСКАЗАНИЕ ВЕРОЯТНОСТЕЙ
# ============================================================

def predict_probabilities(model, source_id):

    probability_map = np.zeros(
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

            logits = model(tensor)

            probabilities = torch.sigmoid(logits)

        probabilities = (
            probabilities[0, 0]
            .cpu()
            .numpy()
        )

        row = patch_index // 4
        col = patch_index % 4

        y = row * PATCH_SIZE
        x = col * PATCH_SIZE

        probability_map[
            y:y + PATCH_SIZE,
            x:x + PATCH_SIZE
        ] = probabilities

    return probability_map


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

    return dice, iou, precision, recall


# ============================================================
# КАРТА ОШИБОК
# ============================================================

def create_error_map(true_mask, pred_mask):

    error_map = np.zeros(
        (*true_mask.shape, 3),
        dtype=np.float32
    )

    tp = (true_mask == 1) & (pred_mask == 1)
    fp = (true_mask == 0) & (pred_mask == 1)
    fn = (true_mask == 1) & (pred_mask == 0)

    error_map[tp] = [0.0, 1.0, 0.0]
    error_map[fp] = [1.0, 0.0, 0.0]
    error_map[fn] = [0.0, 0.3, 1.0]

    return error_map


# ============================================================
# СТАТИСТИКА ВЕРОЯТНОСТЕЙ
# ============================================================

def calculate_probability_statistics(
    probabilities,
    true_mask
):

    corrosion_probabilities = probabilities[
        true_mask == 1
    ]

    background_probabilities = probabilities[
        true_mask == 0
    ]

    print("\nСтатистика вероятностей:")

    print(
        "Настоящая коррозия:"
    )

    print(
        f"Средняя вероятность: "
        f"{corrosion_probabilities.mean():.4f}"
    )

    print(
        f"Медианная вероятность: "
        f"{np.median(corrosion_probabilities):.4f}"
    )

    print(
        "Чистые участки:"
    )

    print(
        f"Средняя вероятность: "
        f"{background_probabilities.mean():.4f}"
    )

    print(
        f"Медианная вероятность: "
        f"{np.median(background_probabilities):.4f}"
    )

    # Доля настоящей коррозии с вероятностью ниже порога
    missed_fraction = np.mean(
        corrosion_probabilities < THRESHOLD
    ) * 100

    # Доля чистых участков с вероятностью выше порога
    false_fraction = np.mean(
        background_probabilities >= THRESHOLD
    ) * 100

    print(
        f"Коррозия с вероятностью ниже {THRESHOLD}: "
        f"{missed_fraction:.2f}%"
    )

    print(
        f"Чистые участки с вероятностью выше {THRESHOLD}: "
        f"{false_fraction:.2f}%"
    )


# ============================================================
# ВИЗУАЛИЗАЦИЯ
# ============================================================

def visualize_image(model, source_id):

    print(f"\nОбрабатываем фотографию {source_id}")

    original = load_original_image(source_id)

    true_mask = load_true_mask(source_id)

    probabilities = predict_probabilities(
        model,
        source_id
    )

    pred_mask = (
        probabilities >= THRESHOLD
    ).astype(np.uint8)

    dice, iou, precision, recall = calculate_metrics(
        true_mask,
        pred_mask
    )

    error_map = create_error_map(
        true_mask,
        pred_mask
    )

    calculate_probability_statistics(
        probabilities,
        true_mask
    )

    # --------------------------------------------------------
    # Создание графика
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 13)
    )

    fig.suptitle(
        f"Карта вероятностей | Фото {source_id} | "
        f"U-Net v2 | Threshold = {THRESHOLD}",
        fontsize=16,
        fontweight="bold"
    )

    # Исходное изображение
    axes[0, 0].imshow(original)

    axes[0, 0].set_title(
        "1. Исходная фотография"
    )

    # Эталонная маска
    axes[0, 1].imshow(original)

    axes[0, 1].imshow(
        true_mask,
        cmap="Greens",
        alpha=0.55,
        vmin=0,
        vmax=1
    )

    axes[0, 1].set_title(
        "2. Эталонная маска"
    )

    # Карта вероятностей
    probability_image = axes[1, 0].imshow(
        probabilities,
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    axes[1, 0].set_title(
        "3. Вероятность коррозии"
    )

    colorbar = fig.colorbar(
        probability_image,
        ax=axes[1, 0],
        fraction=0.046,
        pad=0.04
    )

    colorbar.set_label(
        "Вероятность",
        fontsize=10
    )

    # Карта ошибок
    axes[1, 1].imshow(error_map)

    axes[1, 1].set_title(
        "4. Карта ошибок TP / FP / FN"
    )

    for ax in axes.flat:
        ax.axis("off")

    # Метрики
    metrics_text = (
        f"Dice: {dice:.4f} | "
        f"IoU: {iou:.4f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f}"
    )

    legend = (
        "Карта ошибок: зелёный — TP, "
        "красный — FP, синий — FN\n"
        "Карта вероятностей: 0 — нет коррозии, "
        "1 — высокая вероятность коррозии"
    )

    fig.text(
        0.5,
        0.045,
        legend,
        ha="center",
        fontsize=10
    )

    fig.text(
        0.5,
        0.015,
        metrics_text,
        ha="center",
        fontsize=11
    )

    plt.tight_layout(
        rect=[0, 0.08, 1, 0.94]
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR
        / f"probability_{source_id}.png"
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

    print(f"Сохранено: {output_path}")


# ============================================================
# ЗАПУСК
# ============================================================

def main():

    print(f"Устройство: {DEVICE}")
    print(f"Порог: {THRESHOLD}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = load_model()

    for source_id in SOURCE_IDS:

        visualize_image(
            model,
            source_id
        )

    print("\nАнализ вероятностей завершён.")

    print(
        f"Результаты находятся в: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()
