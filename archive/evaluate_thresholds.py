
from pathlib import Path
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

OUTPUT_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "threshold_results_detailed.csv"
)

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70]

PATCH_SIZE = 512
IMAGE_SIZE = 2048


# ============================================================
# МЕТРИКИ
# ============================================================

def calculate_metrics(true_mask, pred_mask):

    tp = np.sum((true_mask == 1) & (pred_mask == 1))
    fp = np.sum((true_mask == 0) & (pred_mask == 1))
    fn = np.sum((true_mask == 1) & (pred_mask == 0))
    tn = np.sum((true_mask == 0) & (pred_mask == 0))

    eps = 1e-7

    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    accuracy = (tp + tn) / (tp + fp + fn + tn + eps)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn)
    }


# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================

def load_model(device):

    model = UNet().to(device)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


# ============================================================
# ЗАГРУЗКА ЭТАЛОННОЙ МАСКИ
# ============================================================

def load_true_mask(source_id):

    mask_path = DATA_ROOT / "masks" / f"{source_id}.png"

    with Image.open(mask_path) as image:
        original_mask = np.array(image.convert("RGB"))

    true_mask = np.all(
        original_mask == [61, 245, 61],
        axis=2
    ).astype(np.uint8)

    return true_mask


# ============================================================
# ПРЕДСКАЗАНИЕ ДЛЯ ОДНОЙ ФОТОГРАФИИ
# ============================================================

def predict_image(model, source_id, device):

    prediction = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32
    )

    for patch_index in range(16):

        patch_name = f"{source_id}_{patch_index:02d}.png"
        patch_path = PATCH_ROOT / patch_name

        if not patch_path.exists():
            raise FileNotFoundError(
                f"Не найден патч: {patch_path}"
            )

        with Image.open(patch_path) as image:
            image_array = np.array(
                image.convert("RGB")
            ).astype(np.float32) / 255.0

        tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            probabilities = torch.sigmoid(model(tensor))

        probabilities = probabilities[0, 0].cpu().numpy()

        row = patch_index // 4
        col = patch_index % 4

        y = row * PATCH_SIZE
        x = col * PATCH_SIZE

        prediction[
            y:y + PATCH_SIZE,
            x:x + PATCH_SIZE
        ] = probabilities

    return prediction


# ============================================================
# ОСНОВНАЯ ОЦЕНКА
# ============================================================

def evaluate_thresholds():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Устройство: {device}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Не найдена модель: {MODEL_PATH}"
        )

    model = load_model(device)

    image_dir = DATA_ROOT / "images"
    source_paths = sorted(image_dir.glob("*.jpg"))

    if not source_paths:
        raise RuntimeError(
            f"Не найдены фотографии в {image_dir}"
        )

    print(f"Количество исходных фотографий: {len(source_paths)}")
    print(f"Проверяемые пороги: {THRESHOLDS}")

    # Храним вероятности, чтобы не запускать модель
    # повторно для каждого порога.
    predictions_by_image = {}

    true_masks_by_image = {}

    for index, source_path in enumerate(source_paths, start=1):

        source_id = source_path.stem

        print(
            f"Обработка фотографии {source_id} "
            f"({index}/{len(source_paths)})"
        )

        true_mask = load_true_mask(source_id)

        probabilities = predict_image(
            model,
            source_id,
            device
        )

        true_masks_by_image[source_id] = true_mask
        predictions_by_image[source_id] = probabilities

    all_results = []

    # ========================================================
    # ПРОВЕРКА КАЖДОГО ПОРОГА
    # ========================================================

    for threshold in THRESHOLDS:

        print("\n" + "=" * 105)
        print(f"ПОРОГ: {threshold:.2f}")
        print("=" * 105)

        image_results = []

        # Общие счётчики для micro-метрик
        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_tn = 0

        for source_id in predictions_by_image:

            probabilities = predictions_by_image[source_id]
            true_mask = true_masks_by_image[source_id]

            pred_mask = (
                probabilities >= threshold
            ).astype(np.uint8)

            metrics = calculate_metrics(
                true_mask,
                pred_mask
            )

            true_percent = true_mask.mean() * 100
            pred_percent = pred_mask.mean() * 100

            percentage_difference = (
                pred_percent - true_percent
            )

            image_results.append({
                "name": source_id,
                **metrics,
                "true_percent": true_percent,
                "pred_percent": pred_percent,
                "percentage_difference": percentage_difference
            })

            total_tp += metrics["tp"]
            total_fp += metrics["fp"]
            total_fn += metrics["fn"]
            total_tn += metrics["tn"]

        # Вывод результатов по фотографиям
        print(
            f"{'Фото':<8}"
            f"{'Dice':<11}"
            f"{'IoU':<11}"
            f"{'Precision':<13}"
            f"{'Recall':<11}"
            f"{'Эталон %':<12}"
            f"{'Модель %':<12}"
            f"{'Разница':<10}"
        )

        for result in sorted(
            image_results,
            key=lambda x: x["dice"]
        ):

            print(
                f"{result['name']:<8}"
                f"{result['dice']:<11.4f}"
                f"{result['iou']:<11.4f}"
                f"{result['precision']:<13.4f}"
                f"{result['recall']:<11.4f}"
                f"{result['true_percent']:<12.2f}"
                f"{result['pred_percent']:<12.2f}"
                f"{result['percentage_difference']:+.2f}"
            )

        # Macro: среднее по фотографиям
        macro = {}

        for metric in [
            "dice",
            "iou",
            "precision",
            "recall",
            "accuracy"
        ]:
            macro[metric] = np.mean([
                result[metric]
                for result in image_results
            ])

        macro_gt_percent = np.mean([
            result["true_percent"]
            for result in image_results
        ])

        macro_pred_percent = np.mean([
            result["pred_percent"]
            for result in image_results
        ])

        macro_difference = np.mean([
            result["percentage_difference"]
            for result in image_results
        ])

        # Micro: объединение всех пикселей
        micro = calculate_metrics_from_counts(
            total_tp,
            total_fp,
            total_fn,
            total_tn
        )

        total_pixels = (
            total_tp + total_fp + total_fn + total_tn
        )

        micro_gt_percent = (
            (total_tp + total_fn) / total_pixels
        ) * 100

        micro_pred_percent = (
            (total_tp + total_fp) / total_pixels
        ) * 100

        micro_difference = (
            micro_pred_percent - micro_gt_percent
        )

        print("\nMACRO — среднее по фотографиям")

        print(f"Dice:      {macro['dice']:.4f}")
        print(f"IoU:       {macro['iou']:.4f}")
        print(f"Precision: {macro['precision']:.4f}")
        print(f"Recall:    {macro['recall']:.4f}")
        print(f"Accuracy:  {macro['accuracy']:.4f}")

        print(f"Эталонная коррозия:     {macro_gt_percent:.2f}%")
        print(f"Предсказанная коррозия: {macro_pred_percent:.2f}%")
        print(f"Средняя разница:        {macro_difference:+.2f} п.п.")

        print("\nMICRO — объединение всех пикселей")

        print(f"Dice:      {micro['dice']:.4f}")
        print(f"IoU:       {micro['iou']:.4f}")
        print(f"Precision: {micro['precision']:.4f}")
        print(f"Recall:    {micro['recall']:.4f}")
        print(f"Accuracy:  {micro['accuracy']:.4f}")

        print(f"Эталонная коррозия:     {micro_gt_percent:.2f}%")
        print(f"Предсказанная коррозия: {micro_pred_percent:.2f}%")
        print(f"Разница:                {micro_difference:+.2f} п.п.")

        all_results.append({
            "threshold": threshold,
            **{
                f"macro_{key}": value
                for key, value in macro.items()
            },
            "macro_gt_percent": macro_gt_percent,
            "macro_pred_percent": macro_pred_percent,
            "macro_percentage_difference": macro_difference,
            **{
                f"micro_{key}": value
                for key, value in micro.items()
            },
            "micro_gt_percent": micro_gt_percent,
            "micro_pred_percent": micro_pred_percent,
            "micro_percentage_difference": micro_difference
        })

    # ========================================================
    # СВОДНОЕ СРАВНЕНИЕ
    # ========================================================

    print("\n" + "=" * 100)
    print("СВОДНАЯ ТАБЛИЦА ПО ВСЕМ ПОРОГАМ")
    print("=" * 100)

    print(
        f"{'Порог':<10}"
        f"{'Macro Dice':<13}"
        f"{'Macro IoU':<13}"
        f"{'Precision':<13}"
        f"{'Recall':<13}"
        f"{'Разница %':<13}"
        f"{'Micro Dice':<13}"
    )

    for result in all_results:

        print(
            f"{result['threshold']:<10.2f}"
            f"{result['macro_dice']:<13.4f}"
            f"{result['macro_iou']:<13.4f}"
            f"{result['macro_precision']:<13.4f}"
            f"{result['macro_recall']:<13.4f}"
            f"{result['macro_percentage_difference']:+.2f}"
            f"{result['micro_dice']:<13.4f}"
        )

    # Лучший порог по Macro Dice
    best_dice = max(
        all_results,
        key=lambda x: x["macro_dice"]
    )

    # Лучший порог по Micro Dice
    best_micro = max(
        all_results,
        key=lambda x: x["micro_dice"]
    )

    # Минимальная абсолютная средняя ошибка доли коррозии
    best_percentage = min(
        all_results,
        key=lambda x: abs(
            x["macro_percentage_difference"]
        )
    )

    print("\nЛУЧШИЕ РЕЗУЛЬТАТЫ")

    print(
        f"По Macro Dice: "
        f"{best_dice['threshold']:.2f} "
        f"({best_dice['macro_dice']:.4f})"
    )

    print(
        f"По Micro Dice: "
        f"{best_micro['threshold']:.2f} "
        f"({best_micro['micro_dice']:.4f})"
    )

    print(
        f"По средней ошибке процента коррозии: "
        f"{best_percentage['threshold']:.2f} "
        f"({best_percentage['macro_percentage_difference']:+.2f} п.п.)"
    )

    # Сохранение сводной таблицы
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_results)

    print(f"\nCSV сохранён: {OUTPUT_PATH}")


def calculate_metrics_from_counts(tp, fp, fn, tn):

    eps = 1e-7

    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    accuracy = (tp + tn) / (tp + fp + fn + tn + eps)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy
    }


if __name__ == "__main__":
    evaluate_thresholds()
