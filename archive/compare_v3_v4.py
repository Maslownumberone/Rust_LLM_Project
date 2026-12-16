
from pathlib import Path
import csv
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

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
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "comparison_v3_v4"

CHECKPOINTS = {
    "U-Net v3B": (
        PROJECT_ROOT
        / "models"
        / "checkpoints"
        / "best_unet_v3_b.pth"
    ),
    "U-Net v4": (
        PROJECT_ROOT
        / "models"
        / "checkpoints"
        / "best_unet_v4.pth"
    ),
}

# Пороги выбраны по результатам предыдущего сравнения
THRESHOLDS = {
    "U-Net v3B": 0.50,
    "U-Net v4": 0.80,
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PATCH_SIZE = 512
BATCH_SIZE = 4

# Размер каждой панели в итоговом сравнении
PANEL_SIZE = 512
HEADER_HEIGHT = 48


# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================

def load_model(checkpoint_path):

    model = UNet().to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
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
    model.eval()

    return model


# ============================================================
# ЗАГРУЗКА ИЗОБРАЖЕНИЯ И МАСКИ
# ============================================================

def load_image_and_mask(image_path, mask_path):

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    with Image.open(mask_path) as source:
        mask = source.convert("L")

    image_array = (
        np.asarray(image, dtype=np.float32) / 255.0
    )

    mask_array = np.asarray(mask, dtype=np.uint8)
    mask_array = (mask_array > 0).astype(np.uint8)

    return image_array, mask_array


# ============================================================
# РАЗБИЕНИЕ ИЗОБРАЖЕНИЯ НА ПАТЧИ
# ============================================================

def create_patches(image):

    height, width, _ = image.shape

    if (
        height % PATCH_SIZE != 0
        or width % PATCH_SIZE != 0
    ):
        raise ValueError(
            f"Размер изображения {width}x{height} "
            f"не делится на {PATCH_SIZE}"
        )

    patches = []

    for y in range(0, height, PATCH_SIZE):
        for x in range(0, width, PATCH_SIZE):

            patch = image[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            patch = np.transpose(patch, (2, 0, 1))
            patches.append(patch)

    return np.asarray(patches, dtype=np.float32)


# ============================================================
# ПРЕДСКАЗАНИЕ ДЛЯ ПОЛНОГО ИЗОБРАЖЕНИЯ
# ============================================================

@torch.no_grad()
def predict_image(model, image):

    patches = create_patches(image)

    predictions = []

    for start in range(0, len(patches), BATCH_SIZE):

        batch = torch.from_numpy(
            patches[start:start + BATCH_SIZE]
        ).to(DEVICE)

        logits = model(batch)

        probabilities = torch.sigmoid(logits)

        predictions.append(
            probabilities.squeeze(1).cpu().numpy()
        )

    predictions = np.concatenate(
        predictions,
        axis=0
    )

    height, width, _ = image.shape

    probability_map = np.zeros(
        (height, width),
        dtype=np.float32
    )

    patch_index = 0

    for y in range(0, height, PATCH_SIZE):
        for x in range(0, width, PATCH_SIZE):

            probability_map[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] = predictions[patch_index]

            patch_index += 1

    return probability_map


# ============================================================
# РАСЧЁТ МЕТРИК
# ============================================================

def calculate_metrics(prediction, target):

    prediction = prediction.astype(bool)
    target = target.astype(bool)

    tp = np.logical_and(
        prediction,
        target
    ).sum()

    fp = np.logical_and(
        prediction,
        ~target
    ).sum()

    fn = np.logical_and(
        ~prediction,
        target
    ).sum()

    dice = (
        2 * tp
        / (2 * tp + fp + fn + 1e-7)
    )

    iou = (
        tp
        / (tp + fp + fn + 1e-7)
    )

    precision = (
        tp
        / (tp + fp + 1e-7)
    )

    recall = (
        tp
        / (tp + fn + 1e-7)
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "gt_percent": float(target.mean() * 100),
        "pred_percent": float(prediction.mean() * 100),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


# ============================================================
# СОЗДАНИЕ ЦВЕТНОЙ МАСКИ ОШИБОК
# ============================================================

def create_error_overlay(image, prediction, target):

    """
    Зеленый — правильное обнаружение коррозии (TP).
    Красный — ложное обнаружение (FP).
    Синий — пропущенная коррозия (FN).
    """

def create_error_overlay(image, prediction, target):

    """
    Зеленый — правильное обнаружение коррозии (TP).
    Красный — ложное обнаружение (FP).
    Синий — пропущенная коррозия (FN).
    """

    # Приводим массивы к ожидаемым размерам
    image = np.asarray(image, dtype=np.float32)
    prediction = np.asarray(prediction).squeeze().astype(bool)
    target = np.asarray(target).squeeze().astype(bool)

    # Проверяем размерности
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Некорректная форма изображения: {image.shape}"
        )

    if prediction.ndim != 2 or target.ndim != 2:
        raise ValueError(
            f"Некорректные маски: "
            f"prediction={prediction.shape}, target={target.shape}"
        )

    if prediction.shape != target.shape:
        raise ValueError(
            f"Размеры масок не совпадают: "
            f"{prediction.shape} и {target.shape}"
        )

    if image.shape[:2] != target.shape:
        raise ValueError(
            f"Размер изображения {image.shape[:2]} "
            f"не совпадает с маской {target.shape}"
        )

    result = (
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)

    # Области правильных и ошибочных предсказаний
    tp = prediction & target
    fp = prediction & ~target
    fn = ~prediction & target

    # Создаем цветовые слои
    colors = {
        "tp": np.array([0, 255, 0], dtype=np.float32),
        "fp": np.array([255, 0, 0], dtype=np.float32),
        "fn": np.array([0, 100, 255], dtype=np.float32),
    }

    # Используем np.where вместо расширенной индексации.
    # Это позволяет избежать создания огромных временных массивов.
    for mask, color in [
        (tp, colors["tp"]),
        (fp, colors["fp"]),
        (fn, colors["fn"]),
    ]:

        blended = (
            result.astype(np.float32) * 0.45
            + color * 0.55
        )

        result = np.where(
            mask[..., None],
            blended,
            result
        ).astype(np.uint8)

    return Image.fromarray(result)



# ============================================================
# СОЗДАНИЕ ЭТАЛОННОЙ МАСКИ
# ============================================================

def create_ground_truth_image(image, target):

    image_uint8 = (
        np.clip(image, 0, 1) * 255
    ).astype(np.uint8)

    result = image_uint8.copy()

    mask = target.astype(bool)

    result[mask] = (
        result[mask] * 0.35
        + np.array([0, 255, 0]) * 0.65
    ).astype(np.uint8)

    return Image.fromarray(result)


# ============================================================
# СОЗДАНИЕ СРАВНИТЕЛЬНОГО ИЗОБРАЖЕНИЯ
# ============================================================

def create_comparison(
    image,
    target,
    prediction_v3,
    prediction_v4,
    image_name
):

    original = Image.fromarray(
        (np.clip(image, 0, 1) * 255).astype(np.uint8)
    )

    ground_truth = create_ground_truth_image(
        image,
        target
    )

    overlay_v3 = create_error_overlay(
        image,
        prediction_v3,
        target
    )

    overlay_v4 = create_error_overlay(
        image,
        prediction_v4,
        target
    )

    panels = [
        ("Исходное изображение", original),
        ("Эталонная маска", ground_truth),
        ("U-Net v3B (0.50)", overlay_v3),
        ("U-Net v4 (0.80)", overlay_v4),
    ]

    total_width = PANEL_SIZE * len(panels)

    total_height = PANEL_SIZE + HEADER_HEIGHT

    canvas = Image.new(
        "RGB",
        (total_width, total_height),
        (35, 35, 35)
    )

    draw = ImageDraw.Draw(canvas)

    try:
        font = ImageFont.truetype(
            "arial.ttf",
            20
        )
    except OSError:
        font = ImageFont.load_default()

    for index, (title, panel) in enumerate(panels):

        x = index * PANEL_SIZE

        panel = panel.resize(
            (PANEL_SIZE, PANEL_SIZE),
            Image.Resampling.LANCZOS
        )

        canvas.paste(
            panel,
            (x, HEADER_HEIGHT)
        )

        draw.text(
            (x + 10, 12),
            title,
            fill=(255, 255, 255),
            font=font
        )

    output_path = (
        OUTPUT_DIR
        / f"{image_name}_comparison.png"
    )

    canvas.save(output_path)

    return output_path


# ============================================================
# СОХРАНЕНИЕ CSV
# ============================================================

def save_csv(results):

    csv_path = OUTPUT_DIR / "comparison_metrics.csv"

    fieldnames = [
        "image",
        "model",
        "threshold",
        "dice",
        "iou",
        "precision",
        "recall",
        "gt_percent",
        "pred_percent",
        "tp",
        "fp",
        "fn",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:
            writer.writerow(result)

    print(f"\nCSV сохранен: {csv_path}")


# ============================================================
# ВЫВОД СРАВНЕНИЯ
# ============================================================

def print_summary(results):

    print("\n" + "=" * 100)
    print("СРЕДНИЕ МЕТРИКИ НА ВАЛИДАЦИОННОЙ ВЫБОРКЕ")
    print("=" * 100)

    for model_name in CHECKPOINTS:

        model_results = [
            item for item in results
            if item["model"] == model_name
        ]

        print(f"\n{model_name}")

        for metric in [
            "dice",
            "iou",
            "precision",
            "recall",
            "gt_percent",
            "pred_percent",
        ]:

            value = np.mean([
                item[metric]
                for item in model_results
            ])

            print(f"{metric:<15}: {value:.4f}")


# ============================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"Устройство: {DEVICE}")
    print(f"Результаты: {OUTPUT_DIR}")

    image_dir = (
        DATA_ROOT
        / "validation"
        / "images"
    )

    image_files = sorted(
        image_dir.glob("*.jpg")
    )

    if len(image_files) != 15:
        raise RuntimeError(
            f"Ожидалось 15 изображений, "
            f"найдено {len(image_files)}"
        )

    models = {}

    # Загружаем обе модели
    for model_name, checkpoint_path in CHECKPOINTS.items():

        print(f"\nЗагрузка {model_name}...")

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        models[model_name] = load_model(
            checkpoint_path
        )

    results = []

    start_time = time.perf_counter()

    # Обрабатываем фотографии
    for image_path in image_files:

        mask_path = (
            image_path.parent.parent
            / "masks"
            / f"{image_path.stem}.png"
        )

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        image, target = load_image_and_mask(
            image_path,
            mask_path
        )

        print(f"\nОбработка {image_path.name}")

        predictions = {}
        binary_predictions = {}

        # Предсказания двух моделей
        for model_name, model in models.items():

            probability_map = predict_image(
                model,
                image
            )

            threshold = THRESHOLDS[model_name]

            prediction = (
                probability_map >= threshold
            )

            predictions[model_name] = probability_map
            binary_predictions[model_name] = prediction

            metrics = calculate_metrics(
                prediction,
                target
            )

            results.append({
                "image": image_path.name,
                "model": model_name,
                "threshold": threshold,
                **metrics,
            })

            print(
                f"{model_name}: "
                f"Dice={metrics['dice']:.4f}, "
                f"IoU={metrics['iou']:.4f}, "
                f"Precision={metrics['precision']:.4f}, "
                f"Recall={metrics['recall']:.4f}, "
                f"FP={metrics['fp']}"
            )

        # Создаем сравнительную картинку
        output_path = create_comparison(
            image=image,
            target=target,
            prediction_v3=binary_predictions["U-Net v3B"],
            prediction_v4=binary_predictions["U-Net v4"],
            image_name=image_path.stem
        )

        print(f"Сравнение сохранено: {output_path.name}")

    elapsed = time.perf_counter() - start_time

    save_csv(results)

    print_summary(results)

    print("\n" + "=" * 100)
    print(f"Общее время: {elapsed:.2f} сек.")
    print(f"Обработано изображений: {len(image_files)}")
    print(f"Результаты находятся в: {OUTPUT_DIR}")
    print("=" * 100)


if __name__ == "__main__":
    main()
