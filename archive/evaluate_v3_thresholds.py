
from pathlib import Path
import time
import csv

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

CHECKPOINTS = {
    "v3B": PROJECT_ROOT / "models/checkpoints/best_unet_v3_b.pth",
    "v4": PROJECT_ROOT / "models/checkpoints/best_unet_v4.pth",
    "v5": PROJECT_ROOT / "models/checkpoints/best_unet_v5.pth",
    "v6": PROJECT_ROOT / "models/checkpoints/best_unet_v6.pth",
    "v7": PROJECT_ROOT / "models/checkpoints/best_unet_v7.pth",
}

THRESHOLDS = [
    0.4, 0.5, 0.6, 0.7,
    0.8, 0.85, 0.9, 0.95
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PATCH_SIZE = 512
BATCH_SIZE = 4

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation_v7"

SUMMARY_CSV = OUTPUT_DIR / "summary_v7.csv"
PER_IMAGE_CSV = OUTPUT_DIR / "per_image_v7.csv"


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

    mask_array = np.asarray(
        mask,
        dtype=np.uint8
    )

    mask_array = (
        mask_array > 0
    ).astype(np.uint8)

    return image_array, mask_array


# ============================================================
# СОЗДАНИЕ ПАТЧЕЙ
# ============================================================

def create_patches(image):

    height, width, _ = image.shape

    if (
        height % PATCH_SIZE != 0
        or width % PATCH_SIZE != 0
    ):
        raise ValueError(
            f"Размер изображения {height}x{width} "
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

    for start in range(
        0,
        len(patches),
        BATCH_SIZE
    ):

        batch = torch.from_numpy(
            patches[start:start + BATCH_SIZE]
        ).to(
            DEVICE,
            non_blocking=True
        )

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
# МЕТРИКИ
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

    eps = 1e-7

    dice = (
        2 * tp
    ) / (
        2 * tp + fp + fn + eps
    )

    iou = tp / (
        tp + fp + fn + eps
    )

    precision = tp / (
        tp + fp + eps
    )

    recall = tp / (
        tp + fn + eps
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "pred_percent": float(prediction.mean() * 100),
        "gt_percent": float(target.mean() * 100),
    }


# ============================================================
# ОЦЕНКА МОДЕЛИ
# ============================================================

def evaluate_model(
    model,
    image_files,
    thresholds,
    model_name
):

    results = {
        threshold: []
        for threshold in thresholds
    }

    per_image_results = []

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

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

        probability_map = predict_image(
            model,
            image
        )

        for threshold in thresholds:

            prediction = (
                probability_map >= threshold
            )

            metrics = calculate_metrics(
                prediction,
                target
            )

            results[threshold].append(metrics)

            per_image_results.append({
                "model": model_name,
                "image": image_path.name,
                "threshold": threshold,
                **metrics
            })

        print(
            f"[{model_name}] "
            f"Обработано: {image_path.name}"
        )

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    print(f"\nВремя обработки: {elapsed:.2f} сек.")
    print(
        f"Среднее на изображение: "
        f"{elapsed / len(image_files):.2f} сек."
    )

    return results, per_image_results


# ============================================================
# СРЕДНИЕ МЕТРИКИ
# ============================================================

def calculate_averages(metrics_list):

    keys = [
        "dice",
        "iou",
        "precision",
        "recall",
        "pred_percent",
        "gt_percent",
    ]

    return {
        key: float(np.mean([
            item[key] for item in metrics_list
        ]))
        for key in keys
    }


# ============================================================
# ВЫВОД РЕЗУЛЬТАТОВ
# ============================================================

def print_results(model_name, results):

    print("\n" + "=" * 90)
    print(model_name)
    print("=" * 90)

    print(
        f"{'Порог':<10}"
        f"{'Dice':<12}"
        f"{'IoU':<12}"
        f"{'Precision':<14}"
        f"{'Recall':<12}"
        f"{'GT %':<12}"
        f"{'Pred %':<12}"
    )

    for threshold, metrics_list in results.items():

        averages = calculate_averages(
            metrics_list
        )

        print(
            f"{threshold:<10.2f}"
            f"{averages['dice']:<12.4f}"
            f"{averages['iou']:<12.4f}"
            f"{averages['precision']:<14.4f}"
            f"{averages['recall']:<12.4f}"
            f"{averages['gt_percent']:<12.2f}"
            f"{averages['pred_percent']:<12.2f}"
        )


# ============================================================
# СОХРАНЕНИЕ CSV
# ============================================================

def save_csv(summary_rows, per_image_rows):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_fields = [
        "model",
        "threshold",
        "macro_dice",
        "macro_iou",
        "macro_precision",
        "macro_recall",
        "gt_percent",
        "pred_percent",
    ]

    with open(
        SUMMARY_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary_fields
        )

        writer.writeheader()
        writer.writerows(summary_rows)

    per_image_fields = [
        "model",
        "image",
        "threshold",
        "dice",
        "iou",
        "precision",
        "recall",
        "pred_percent",
        "gt_percent",
    ]

    with open(
        PER_IMAGE_CSV,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=per_image_fields
        )

        writer.writeheader()
        writer.writerows(per_image_rows)

    print("\nCSV сохранены:")
    print(SUMMARY_CSV)
    print(PER_IMAGE_CSV)


# ============================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():

    print("=" * 90)
    print("СРАВНЕНИЕ U-NET V3B / V4 / V5 / V6 / V7")
    print("=" * 90)

    print(f"Устройство: {DEVICE}")
    print(f"Пороги: {THRESHOLDS}")
    print(f"Batch Size: {BATCH_SIZE}")

    validation_images_dir = (
        DATA_ROOT / "validation" / "images"
    )

    image_files = sorted(
        validation_images_dir.glob("*.jpg")
    )

    if len(image_files) != 15:
        raise RuntimeError(
            f"Ожидалось 15 изображений, "
            f"найдено: {len(image_files)}"
        )

    all_results = {}

    all_summary_rows = []
    all_per_image_rows = []

    for model_name, checkpoint_path in CHECKPOINTS.items():

        print("\n" + "#" * 90)
        print(f"ЗАГРУЗКА МОДЕЛИ: {model_name}")
        print("#" * 90)

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        model = load_model(checkpoint_path)

        results, per_image_results = evaluate_model(
            model,
            image_files,
            THRESHOLDS,
            model_name
        )

        all_results[model_name] = results

        all_per_image_rows.extend(
            per_image_results
        )

        print_results(
            model_name,
            results
        )

        for threshold, metrics_list in results.items():

            averages = calculate_averages(
                metrics_list
            )

            all_summary_rows.append({
                "model": model_name,
                "threshold": threshold,
                "macro_dice": averages["dice"],
                "macro_iou": averages["iou"],
                "macro_precision": averages["precision"],
                "macro_recall": averages["recall"],
                "gt_percent": averages["gt_percent"],
                "pred_percent": averages["pred_percent"],
            })

        del model

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    # ========================================================
    # СРАВНЕНИЕ DICE
    # ========================================================

    print("\n" + "=" * 90)
    print("СРАВНЕНИЕ МОДЕЛЕЙ ПО MACRO DICE")
    print("=" * 90)

    print(
        f"{'Модель':<12}"
        + "".join(
            f"{threshold:<10.2f}"
            for threshold in THRESHOLDS
        )
    )

    for model_name, results in all_results.items():

        values = []

        for threshold in THRESHOLDS:

            dice = np.mean([
                item["dice"]
                for item in results[threshold]
            ])

            values.append(dice)

        print(
            f"{model_name:<12}"
            + "".join(
                f"{value:<10.4f}"
                for value in values
            )
        )

    # ========================================================
    # ЛУЧШИЙ ПОРОГ
    # ========================================================

    print("\nЛУЧШИЙ ПОРОГ ДЛЯ КАЖДОЙ МОДЕЛИ")

    for model_name, results in all_results.items():

        best_threshold = max(
            THRESHOLDS,
            key=lambda threshold: np.mean([
                item["dice"]
                for item in results[threshold]
            ])
        )

        best_metrics = calculate_averages(
            results[best_threshold]
        )

        print(
            f"{model_name}: "
            f"threshold={best_threshold:.2f}, "
            f"Dice={best_metrics['dice']:.4f}, "
            f"IoU={best_metrics['iou']:.4f}, "
            f"Precision={best_metrics['precision']:.4f}, "
            f"Recall={best_metrics['recall']:.4f}"
        )

    # ========================================================
    # СОХРАНЕНИЕ
    # ========================================================

    save_csv(
        all_summary_rows,
        all_per_image_rows
    )

    print("\nОЦЕНКА ЗАВЕРШЕНА.")


if __name__ == "__main__":
    main()
