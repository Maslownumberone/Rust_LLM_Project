
from pathlib import Path
import csv
import time

import numpy as np
import torch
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
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_unet_v3_b.pth"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "test_evaluation"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PATCH_SIZE = 512
BATCH_SIZE = 4
THRESHOLD = 0.5


# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================

def load_model():
    model = UNet().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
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

    print(f"Модель загружена: {CHECKPOINT_PATH.name}")
    print(f"Устройство: {DEVICE}")

    return model


# ============================================================
# ЗАГРУЗКА ИЗОБРАЖЕНИЯ И МАСКИ
# ============================================================

def load_image_and_mask(image_path, mask_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    with Image.open(mask_path) as source:
        mask = source.convert("L")

    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    mask_array = np.asarray(
        mask,
        dtype=np.uint8
    )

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

            patch = np.transpose(
                patch,
                (2, 0, 1)
            )

            patches.append(patch)

    return np.asarray(
        patches,
        dtype=np.float32
    )


# ============================================================
# ПРЕДСКАЗАНИЕ
# ============================================================

@torch.inference_mode()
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

    height, width = image.shape[:2]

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
    ) / (
        2 * tp + fp + fn + 1e-7
    )

    iou = tp / (
        tp + fp + fn + 1e-7
    )

    precision = tp / (
        tp + fp + 1e-7
    )

    recall = tp / (
        tp + fn + 1e-7
    )

    gt_percent = target.mean() * 100
    pred_percent = prediction.mean() * 100

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "gt_percent": float(gt_percent),
        "pred_percent": float(pred_percent),
        "difference": float(pred_percent - gt_percent),
    }


# ============================================================
# СОХРАНЕНИЕ ВИЗУАЛЬНЫХ РЕЗУЛЬТАТОВ
# ============================================================

def save_visual_results(
    image,
    target,
    prediction,
    image_name
):
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Предсказанная маска
    pred_image = Image.fromarray(
        prediction.astype(np.uint8) * 255
    )

    pred_image.save(
        RESULTS_DIR / f"{image_name}_prediction.png"
    )

    # Эталонная маска
    gt_image = Image.fromarray(
        target.astype(np.uint8) * 255
    )

    gt_image.save(
        RESULTS_DIR / f"{image_name}_ground_truth.png"
    )

    # Цветовая карта ошибок:
    # зелёный — правильное обнаружение (TP)
    # красный — ложное обнаружение (FP)
    # синий — пропущенная коррозия (FN)

    error_map = np.zeros(
        (*target.shape, 3),
        dtype=np.uint8
    )

    tp = (prediction == 1) & (target == 1)
    fp = (prediction == 1) & (target == 0)
    fn = (prediction == 0) & (target == 1)

    error_map[tp] = [0, 255, 0]
    error_map[fp] = [255, 0, 0]
    error_map[fn] = [0, 0, 255]

    Image.fromarray(error_map).save(
        RESULTS_DIR / f"{image_name}_errors.png"
    )

    # Наложение предсказания на оригинал
    overlay = image.copy()

    corrosion_area = prediction == 1

    red = np.zeros_like(overlay)
    red[:, :, 0] = 1.0

    overlay[corrosion_area] = (
        overlay[corrosion_area] * 0.5
        + red[corrosion_area] * 0.5
    )

    overlay = np.clip(
        overlay * 255,
        0,
        255
    ).astype(np.uint8)

    Image.fromarray(overlay).save(
        RESULTS_DIR / f"{image_name}_overlay.png"
    )


# ============================================================
# СОХРАНЕНИЕ CSV
# ============================================================

def save_csv(results):
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = RESULTS_DIR / "test_metrics.csv"

    fieldnames = [
        "image",
        "dice",
        "iou",
        "precision",
        "recall",
        "gt_percent",
        "pred_percent",
        "difference"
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
        writer.writerows(results)

    print(f"\nCSV сохранён: {csv_path}")


# ============================================================
# ВЫВОД СРЕДНИХ ПОКАЗАТЕЛЕЙ
# ============================================================

def print_average_metrics(results):
    metric_names = [
        "dice",
        "iou",
        "precision",
        "recall",
        "gt_percent",
        "pred_percent",
        "difference"
    ]

    print("\nСРЕДНИЕ ПОКАЗАТЕЛИ")
    print("-" * 55)

    for metric in metric_names:
        values = [
            result[metric]
            for result in results
        ]

        print(
            f"{metric:<15}: {np.mean(values):.4f}"
        )


# ============================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():
    print("=" * 65)
    print("ОЦЕНКА МОДЕЛИ НА ТЕСТОВОЙ ВЫБОРКЕ")
    print("=" * 65)

    print(f"Устройство: {DEVICE}")
    print(f"Порог: {THRESHOLD}")
    print(f"Batch Size: {BATCH_SIZE}")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    images_dir = DATA_ROOT / "test" / "images"
    masks_dir = DATA_ROOT / "test" / "masks"

    image_files = sorted(
        images_dir.glob("*.jpg")
    )

    if len(image_files) != 15:
        raise RuntimeError(
            f"Ожидалось 15 фотографий, "
            f"найдено {len(image_files)}"
        )

    model = load_model()

    results = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    for index, image_path in enumerate(
        image_files,
        start=1
    ):
        mask_path = masks_dir / f"{image_path.stem}.png"

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        image, target = load_image_and_mask(
            image_path,
            mask_path
        )

        probability_map = predict_image(
            model,
            image
        )

        prediction = (
            probability_map >= THRESHOLD
        ).astype(np.uint8)

        metrics = calculate_metrics(
            prediction,
            target
        )

        metrics["image"] = image_path.name

        results.append(metrics)

        save_visual_results(
            image,
            target,
            prediction,
            image_path.stem
        )

        print(
            f"{index:02d}/15 {image_path.name} | "
            f"Dice: {metrics['dice']:.4f} | "
            f"IoU: {metrics['iou']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f}"
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    print_average_metrics(results)

    print("\nВРЕМЯ ОБРАБОТКИ")
    print(f"Общее время: {elapsed:.2f} сек.")
    print(
        f"Среднее на изображение: "
        f"{elapsed / len(image_files):.2f} сек."
    )

    save_csv(results)

    print("\nОценка завершена.")
    print(f"Результаты находятся в: {RESULTS_DIR}")

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
