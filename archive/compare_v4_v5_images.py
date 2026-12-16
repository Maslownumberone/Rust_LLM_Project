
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
    PROJECT_ROOT / "data" / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
)

IMAGES_DIR = DATA_ROOT / "validation" / "images"
MASKS_DIR = DATA_ROOT / "validation" / "masks"

CHECKPOINT_V4 = (
    PROJECT_ROOT / "models" / "checkpoints"
    / "best_unet_v4.pth"
)

CHECKPOINT_V5 = (
    PROJECT_ROOT / "models" / "checkpoints"
    / "best_unet_v5.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "results"
    / "comparison_v4_v5"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PATCH_SIZE = 512
BATCH_SIZE = 4

# Рабочие пороги моделей
THRESHOLD_V4 = 0.8
THRESHOLD_V5 = 0.4

# Дополнительный одинаковый порог
COMMON_THRESHOLD = 0.8

# Цвета карты ошибок
COLOR_TP = [0, 255, 0]       # Зелёный
COLOR_FP = [255, 0, 0]       # Красный
COLOR_FN = [0, 0, 255]       # Синий
COLOR_TN = [0, 0, 0]         # Чёрный


# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================

def load_model(checkpoint_path, model_name):

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Не найдена модель {model_name}: "
            f"{checkpoint_path}"
        )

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

    print(f"Модель {model_name} загружена.")

    return model


# ============================================================
# ЗАГРУЗКА ИЗОБРАЖЕНИЯ И МАСКИ
# ============================================================

def load_image_and_mask(image_path, mask_path):

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    with Image.open(mask_path) as source:
        mask = source.convert("L")

    if image.size != mask.size:
        raise ValueError(
            f"Размеры изображения и маски не совпадают: "
            f"{image_path.name}"
        )

    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    mask_array = (
        np.asarray(mask, dtype=np.uint8) > 0
    )

    return image, image_array, mask_array


# ============================================================
# РАЗБИЕНИЕ НА ПАТЧИ
# ============================================================

def create_patches(image_array):

    height, width, _ = image_array.shape

    padded_height = (
        (height + PATCH_SIZE - 1) // PATCH_SIZE
    ) * PATCH_SIZE

    padded_width = (
        (width + PATCH_SIZE - 1) // PATCH_SIZE
    ) * PATCH_SIZE

    padded = np.zeros(
        (padded_height, padded_width, 3),
        dtype=np.float32
    )

    padded[:height, :width] = image_array

    patches = []
    coordinates = []

    for y in range(0, padded_height, PATCH_SIZE):
        for x in range(0, padded_width, PATCH_SIZE):

            patch = padded[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            patch = np.transpose(
                patch,
                (2, 0, 1)
            )

            patches.append(patch)
            coordinates.append((x, y))

    return (
        np.asarray(patches, dtype=np.float32),
        coordinates,
        padded_height,
        padded_width
    )


# ============================================================
# ПРЕДСКАЗАНИЕ ОДНОЙ ФОТОГРАФИИ
# ============================================================

@torch.inference_mode()
def predict_image(model, image_array):

    height, width, _ = image_array.shape

    (
        patches,
        coordinates,
        padded_height,
        padded_width
    ) = create_patches(image_array)

    probability_map = np.zeros(
        (padded_height, padded_width),
        dtype=np.float32
    )

    for start in range(0, len(patches), BATCH_SIZE):

        batch = torch.from_numpy(
            patches[start:start + BATCH_SIZE]
        ).to(DEVICE)

        logits = model(batch)

        probabilities = torch.sigmoid(logits)

        probabilities = (
            probabilities.squeeze(1).cpu().numpy()
        )

        for index, probability in enumerate(probabilities):

            x, y = coordinates[start + index]

            probability_map[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] = probability

    return probability_map[:height, :width]


# ============================================================
# РАСЧЁТ МЕТРИК
# ============================================================

def calculate_metrics(probability_map, target, threshold):

    prediction = probability_map >= threshold

    tp = np.count_nonzero(
        prediction & target
    )

    fp = np.count_nonzero(
        prediction & ~target
    )

    fn = np.count_nonzero(
        ~prediction & target
    )

    tn = np.count_nonzero(
        ~prediction & ~target
    )

    dice = (
        2 * tp / (2 * tp + fp + fn)
        if (2 * tp + fp + fn) > 0
        else 1.0
    )

    iou = (
        tp / (tp + fp + fn)
        if (tp + fp + fn) > 0
        else 1.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    accuracy = (
        (tp + tn) / (tp + tn + fp + fn)
    )

    total_pixels = target.size

    gt_percent = (
        np.count_nonzero(target)
        / total_pixels * 100
    )

    pred_percent = (
        np.count_nonzero(prediction)
        / total_pixels * 100
    )

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "gt_percent": gt_percent,
        "pred_percent": pred_percent,
        "prediction": prediction
    }


# ============================================================
# СОХРАНЕНИЕ ПРЕДСКАЗАНИЯ
# ============================================================

def save_prediction(
    image,
    target,
    prediction,
    probability_map,
    output_folder,
    model_name
):

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # Бинарная маска
    mask_image = (
        prediction.astype(np.uint8) * 255
    )

    Image.fromarray(mask_image).save(
        output_folder / f"{model_name}_prediction.png"
    )

    # Карта вероятностей
    probability_image = (
        np.clip(probability_map, 0, 1) * 255
    ).astype(np.uint8)

    Image.fromarray(probability_image).save(
        output_folder / f"{model_name}_probability.png"
    )

    # Карта ошибок
    error_map = np.zeros(
        (*target.shape, 3),
        dtype=np.uint8
    )

    tp = prediction & target
    fp = prediction & ~target
    fn = ~prediction & target

    error_map[tp] = COLOR_TP
    error_map[fp] = COLOR_FP
    error_map[fn] = COLOR_FN

    Image.fromarray(error_map).save(
        output_folder / f"{model_name}_errors.png"
    )

    # Наложение предсказания на оригинал
    original = np.asarray(
        image,
        dtype=np.uint8
    )

    overlay = original.copy()

    overlay[tp] = (
        original[tp] * 0.5
        + np.array(COLOR_TP) * 0.5
    ).astype(np.uint8)

    overlay[fp] = (
        original[fp] * 0.5
        + np.array(COLOR_FP) * 0.5
    ).astype(np.uint8)

    overlay[fn] = (
        original[fn] * 0.5
        + np.array(COLOR_FN) * 0.5
    ).astype(np.uint8)

    Image.fromarray(overlay).save(
        output_folder / f"{model_name}_overlay.png"
    )


# ============================================================
# СОХРАНЕНИЕ CSV
# ============================================================

def save_csv(path, rows):

    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# СВОДНАЯ СТАТИСТИКА
# ============================================================

def calculate_summary(rows):

    grouped = {}

    for row in rows:

        key = (
            row["model"],
            row["threshold"]
        )

        if key not in grouped:
            grouped[key] = []

        grouped[key].append(row)

    summary = []

    for (model, threshold), items in grouped.items():

        count = len(items)

        macro_dice = np.mean([
            item["dice"] for item in items
        ])

        macro_iou = np.mean([
            item["iou"] for item in items
        ])

        macro_precision = np.mean([
            item["precision"] for item in items
        ])

        macro_recall = np.mean([
            item["recall"] for item in items
        ])

        total_tp = sum(
            item["tp"] for item in items
        )

        total_fp = sum(
            item["fp"] for item in items
        )

        total_fn = sum(
            item["fn"] for item in items
        )

        micro_dice = (
            2 * total_tp
            / (2 * total_tp + total_fp + total_fn)
        )

        micro_iou = (
            total_tp
            / (total_tp + total_fp + total_fn)
        )

        micro_precision = (
            total_tp / (total_tp + total_fp)
            if total_tp + total_fp > 0
            else 0
        )

        micro_recall = (
            total_tp / (total_tp + total_fn)
            if total_tp + total_fn > 0
            else 0
        )

        summary.append({
            "model": model,
            "threshold": threshold,
            "images": count,
            "macro_dice": macro_dice,
            "macro_iou": macro_iou,
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "micro_dice": micro_dice,
            "micro_iou": micro_iou,
            "micro_precision": micro_precision,
            "micro_recall": micro_recall
        })

    return summary


# ============================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():

    print("=" * 75)
    print("СРАВНЕНИЕ U-NET V4 И V5 ПО КАЖДОЙ ФОТОГРАФИИ")
    print("=" * 75)

    print(f"Устройство: {DEVICE}")
    print(f"Порог v4: {THRESHOLD_V4}")
    print(f"Порог v5: {THRESHOLD_V5}")
    print(f"Общий порог: {COMMON_THRESHOLD}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_v4 = load_model(
        CHECKPOINT_V4,
        "v4"
    )

    model_v5 = load_model(
        CHECKPOINT_V5,
        "v5"
    )

    image_files = sorted(
        IMAGES_DIR.glob("*.jpg")
    )

    if not image_files:
        raise RuntimeError(
            f"Не найдены изображения: {IMAGES_DIR}"
        )

    rows = []

    start_time = time.time()

    for image_number, image_path in enumerate(
        image_files,
        start=1
    ):

        mask_path = (
            MASKS_DIR / f"{image_path.stem}.png"
        )

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        image, image_array, target = (
            load_image_and_mask(
                image_path,
                mask_path
            )
        )

        # Предсказания обеих моделей
        probability_v4 = predict_image(
            model_v4,
            image_array
        )

        probability_v5 = predict_image(
            model_v5,
            image_array
        )

        # Рабочие пороги
        metrics_v4 = calculate_metrics(
            probability_v4,
            target,
            THRESHOLD_V4
        )

        metrics_v5 = calculate_metrics(
            probability_v5,
            target,
            THRESHOLD_V5
        )

        # Одинаковый порог
        metrics_v4_common = calculate_metrics(
            probability_v4,
            target,
            COMMON_THRESHOLD
        )

        metrics_v5_common = calculate_metrics(
            probability_v5,
            target,
            COMMON_THRESHOLD
        )

        # Папка конкретной фотографии
        image_output = OUTPUT_DIR / image_path.stem
        image_output.mkdir(
            parents=True,
            exist_ok=True
        )

        # Сохраняем оригинал и эталон
        image.save(
            image_output / "original.png"
        )

        Image.fromarray(
            target.astype(np.uint8) * 255
        ).save(
            image_output / "ground_truth.png"
        )

        # Сохраняем рабочие предсказания
        save_prediction(
            image,
            target,
            metrics_v4["prediction"],
            probability_v4,
            image_output,
            "v4"
        )

        save_prediction(
            image,
            target,
            metrics_v5["prediction"],
            probability_v5,
            image_output,
            "v5"
        )

        # Добавляем результаты в CSV
        for model_name, threshold, metrics in [
            ("v4", THRESHOLD_V4, metrics_v4),
            ("v5", THRESHOLD_V5, metrics_v5),
            (
                "v4_common",
                COMMON_THRESHOLD,
                metrics_v4_common
            ),
            (
                "v5_common",
                COMMON_THRESHOLD,
                metrics_v5_common
            )
        ]:

            rows.append({
                "image": image_path.name,
                "model": model_name,
                "threshold": threshold,
                "dice": metrics["dice"],
                "iou": metrics["iou"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "accuracy": metrics["accuracy"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "tn": metrics["tn"],
                "gt_percent": metrics["gt_percent"],
                "pred_percent": metrics["pred_percent"]
            })

        # Вывод результатов фотографии
        print(
            f"\n{image_number}/{len(image_files)} "
            f"{image_path.name}"
        )

        print(
            f"v4 | Dice: {metrics_v4['dice']:.4f} "
            f"| P: {metrics_v4['precision']:.4f} "
            f"| R: {metrics_v4['recall']:.4f} "
            f"| FP: {metrics_v4['fp']}"
        )

        print(
            f"v5 | Dice: {metrics_v5['dice']:.4f} "
            f"| P: {metrics_v5['precision']:.4f} "
            f"| R: {metrics_v5['recall']:.4f} "
            f"| FP: {metrics_v5['fp']}"
        )

    # Сохраняем подробные результаты
    save_csv(
        OUTPUT_DIR / "per_image_metrics.csv",
        rows
    )

    # Сводная статистика
    summary = calculate_summary(rows)

    save_csv(
        OUTPUT_DIR / "summary_metrics.csv",
        summary
    )

    elapsed = time.time() - start_time

    print("\n" + "=" * 75)
    print("СВОДНЫЕ РЕЗУЛЬТАТЫ")
    print("=" * 75)

    for item in summary:

        print(
            f"\n{item['model']} | "
            f"Threshold: {item['threshold']}"
        )

        print(
            f"Macro Dice: {item['macro_dice']:.4f}"
        )

        print(
            f"Macro IoU: {item['macro_iou']:.4f}"
        )

        print(
            f"Macro Precision: "
            f"{item['macro_precision']:.4f}"
        )

        print(
            f"Macro Recall: "
            f"{item['macro_recall']:.4f}"
        )

        print(
            f"Micro Dice: {item['micro_dice']:.4f}"
        )

        print(
            f"Micro IoU: {item['micro_iou']:.4f}"
        )

    print("\n" + "=" * 75)
    print("СРАВНЕНИЕ ЗАВЕРШЕНО")
    print("=" * 75)

    print(f"Изображений: {len(image_files)}")
    print(f"Время: {elapsed:.2f} сек.")
    print(f"Результаты: {OUTPUT_DIR}")

    print("\nCSV:")
    print(OUTPUT_DIR / "per_image_metrics.csv")
    print(OUTPUT_DIR / "summary_metrics.csv")

    del model_v4
    del model_v5

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
