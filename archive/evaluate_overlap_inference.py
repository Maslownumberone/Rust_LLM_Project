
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

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "overlap_analysis"

MODEL_THRESHOLD = 0.60

PATCH_SIZE = 512
OVERLAP = 128
STRIDE = PATCH_SIZE - OVERLAP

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
        image = image.convert("RGB")

        if image.size != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(
                f"Неверный размер изображения {source_id}: "
                f"{image.size}"
            )

        return np.array(image)


# ============================================================
# ЗАГРУЗКА ЭТАЛОННОЙ МАСКИ
# ============================================================

def load_true_mask(source_id):

    mask_path = DATA_ROOT / "masks" / f"{source_id}.png"

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    with Image.open(mask_path) as image:
        mask = np.array(image.convert("RGB"))

    return np.all(
        mask == [61, 245, 61],
        axis=2
    ).astype(np.uint8)


# ============================================================
# ПРЕОБРАЗОВАНИЕ ПАТЧА В ТЕНЗОР
# ============================================================

def image_to_tensor(image):

    image = image.astype(np.float32) / 255.0

    tensor = torch.from_numpy(
        image.transpose(2, 0, 1).copy()
    )

    return tensor.unsqueeze(0).to(DEVICE)


# ============================================================
# ПОЛУЧЕНИЕ ВЕРОЯТНОСТЕЙ МОДЕЛИ
# ============================================================

def predict_patch(model, patch):

    tensor = image_to_tensor(patch)

    with torch.no_grad():

        logits = model(tensor)

        probabilities = torch.sigmoid(logits)

    return (
        probabilities[0, 0]
        .cpu()
        .numpy()
    )


# ============================================================
# ОБЫЧНАЯ ОБРАБОТКА БЕЗ ПЕРЕКРЫТИЯ
# ============================================================

def predict_standard(model, source_id):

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
            patch = np.array(image.convert("RGB"))

        probabilities = predict_patch(
            model,
            patch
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
# ПОЗИЦИИ ПАТЧЕЙ С ПЕРЕКРЫТИЕМ
# ============================================================

def get_patch_positions():

    positions = list(
        range(
            0,
            IMAGE_SIZE - PATCH_SIZE + 1,
            STRIDE
        )
    )

    last_position = IMAGE_SIZE - PATCH_SIZE

    if positions[-1] != last_position:
        positions.append(last_position)

    return positions


# ============================================================
# ВЕСОВАЯ МАСКА ДЛЯ ОБЪЕДИНЕНИЯ ПАТЧЕЙ
# ============================================================

def create_blending_window():

    window_1d = torch.hann_window(
        PATCH_SIZE,
        periodic=False
    )

    # Не допускаем нулевого веса на краях.
    window_1d = window_1d.clamp(min=0.05)

    window_2d = (
        window_1d[:, None]
        * window_1d[None, :]
    )

    return window_2d.numpy().astype(np.float32)


# ============================================================
# ОБРАБОТКА С ПЕРЕКРЫТИЕМ
# ============================================================

def predict_overlap(model, original_image):

    positions = get_patch_positions()

    probability_sum = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32
    )

    weight_sum = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE),
        dtype=np.float32
    )

    blending_window = create_blending_window()

    patch_count = 0

    for y in positions:

        for x in positions:

            patch = original_image[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            probabilities = predict_patch(
                model,
                patch
            )

            probability_sum[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] += probabilities * blending_window

            weight_sum[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] += blending_window

            patch_count += 1

    if np.any(weight_sum == 0):
        raise RuntimeError(
            "Обнаружены пиксели без предсказаний модели."
        )

    probability_map = probability_sum / weight_sum

    return probability_map, patch_count


# ============================================================
# РАСЧЁТ МЕТРИК
# ============================================================

def calculate_metrics(true_mask, pred_mask):

    tp = int(np.sum(
        (true_mask == 1) & (pred_mask == 1)
    ))

    fp = int(np.sum(
        (true_mask == 0) & (pred_mask == 1)
    ))

    fn = int(np.sum(
        (true_mask == 1) & (pred_mask == 0)
    ))

    tn = int(np.sum(
        (true_mask == 0) & (pred_mask == 0)
    ))

    eps = 1e-7

    dice = 2 * tp / (2 * tp + fp + fn + eps)

    iou = tp / (tp + fp + fn + eps)

    precision = tp / (tp + fp + eps)

    recall = tp / (tp + fn + eps)

    accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

    true_percent = true_mask.mean() * 100

    pred_percent = pred_mask.mean() * 100

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "true_percent": true_percent,
        "pred_percent": pred_percent,
        "difference": pred_percent - true_percent,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


# ============================================================
# ОЦЕНКА ОДНОЙ ФОТОГРАФИИ
# ============================================================

def evaluate_image(model, source_id):

    print(f"\nОбрабатываем фотографию {source_id}")

    original_image = load_original_image(source_id)

    true_mask = load_true_mask(source_id)

    # Обычное предсказание
    standard_probabilities = predict_standard(
        model,
        source_id
    )

    standard_prediction = (
        standard_probabilities >= MODEL_THRESHOLD
    ).astype(np.uint8)

    standard_metrics = calculate_metrics(
        true_mask,
        standard_prediction
    )

    # Предсказание с перекрытием
    overlap_probabilities, patch_count = predict_overlap(
        model,
        original_image
    )

    overlap_prediction = (
        overlap_probabilities >= MODEL_THRESHOLD
    ).astype(np.uint8)

    overlap_metrics = calculate_metrics(
        true_mask,
        overlap_prediction
    )

    print(f"Количество патчей overlap: {patch_count}")

    print(
        f"Standard Dice: "
        f"{standard_metrics['dice']:.4f}"
    )

    print(
        f"Overlap Dice: "
        f"{overlap_metrics['dice']:.4f}"
    )

    print(
        f"Standard IoU: "
        f"{standard_metrics['iou']:.4f}"
    )

    print(
        f"Overlap IoU: "
        f"{overlap_metrics['iou']:.4f}"
    )

    return {
        "name": source_id,
        "standard": standard_metrics,
        "overlap": overlap_metrics
    }


# ============================================================
# ВЫВОД СРАВНЕНИЯ
# ============================================================

def print_results(results):

    print("\n")
    print("=" * 125)

    print(
        f"{'Фото':<8}"
        f"{'Dice обыч.':<13}"
        f"{'Dice overlap':<15}"
        f"{'IoU обыч.':<13}"
        f"{'IoU overlap':<15}"
        f"{'Pred обыч. %':<15}"
        f"{'Pred overlap %':<16}"
    )

    print("=" * 125)

    for result in results:

        standard = result["standard"]
        overlap = result["overlap"]

        print(
            f"{result['name']:<8}"
            f"{standard['dice']:<13.4f}"
            f"{overlap['dice']:<15.4f}"
            f"{standard['iou']:<13.4f}"
            f"{overlap['iou']:<15.4f}"
            f"{standard['pred_percent']:<15.2f}"
            f"{overlap['pred_percent']:<16.2f}"
        )

    print("=" * 125)


# ============================================================
# СРЕДНИЕ ПОКАЗАТЕЛИ
# ============================================================

def calculate_averages(results, mode):

    metrics = [
        "dice",
        "iou",
        "precision",
        "recall",
        "accuracy"
    ]

    averages = {}

    for metric in metrics:

        averages[metric] = np.mean([
            result[mode][metric]
            for result in results
        ])

    # Средняя абсолютная ошибка площади
    averages["area_mae"] = np.mean([
        abs(result[mode]["difference"])
        for result in results
    ])

    # Средняя знаковая ошибка площади
    averages["area_bias"] = np.mean([
        result[mode]["difference"]
        for result in results
    ])

    # Micro-метрики по всем пикселям
    tp = sum(result[mode]["tp"] for result in results)
    fp = sum(result[mode]["fp"] for result in results)
    fn = sum(result[mode]["fn"] for result in results)
    tn = sum(result[mode]["tn"] for result in results)

    eps = 1e-7

    averages["micro_dice"] = (
        2 * tp / (2 * tp + fp + fn + eps)
    )

    averages["micro_iou"] = (
        tp / (tp + fp + fn + eps)
    )

    averages["micro_precision"] = (
        tp / (tp + fp + eps)
    )

    averages["micro_recall"] = (
        tp / (tp + fn + eps)
    )

    averages["micro_accuracy"] = (
        (tp + tn) / (tp + tn + fp + fn + eps)
    )

    return averages


def print_averages(results):

    standard = calculate_averages(
        results,
        "standard"
    )

    overlap = calculate_averages(
        results,
        "overlap"
    )

    print("\nСРЕДНИЕ MACRO-МЕТРИКИ")
    print("-" * 80)

    print(
        f"{'Метрика':<25}"
        f"{'Standard':<20}"
        f"{'Overlap':<20}"
        f"{'Изменение':<15}"
    )

    print("-" * 80)

    for metric in [
        "dice",
        "iou",
        "precision",
        "recall",
        "accuracy",
        "area_mae",
        "area_bias"
    ]:

        delta = overlap[metric] - standard[metric]

        print(
            f"{metric:<25}"
            f"{standard[metric]:<20.4f}"
            f"{overlap[metric]:<20.4f}"
            f"{delta:+.4f}"
        )

    print("\nMICRO-МЕТРИКИ")
    print("-" * 80)

    for metric in [
        "micro_dice",
        "micro_iou",
        "micro_precision",
        "micro_recall",
        "micro_accuracy"
    ]:

        delta = overlap[metric] - standard[metric]

        print(
            f"{metric:<25}"
            f"{standard[metric]:<20.4f}"
            f"{overlap[metric]:<20.4f}"
            f"{delta:+.4f}"
        )


# ============================================================
# СОХРАНЕНИЕ РЕЗУЛЬТАТОВ В CSV
# ============================================================

def save_results(results):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = OUTPUT_DIR / "overlap_comparison.csv"

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Фото",
            "Метод",
            "Dice",
            "IoU",
            "Precision",
            "Recall",
            "Accuracy",
            "Эталон %",
            "Предсказание %",
            "Разница п.п.",
            "TP",
            "FP",
            "FN",
            "TN"
        ])

        for result in results:

            for mode in ["standard", "overlap"]:

                metrics = result[mode]

                writer.writerow([
                    result["name"],
                    mode,
                    metrics["dice"],
                    metrics["iou"],
                    metrics["precision"],
                    metrics["recall"],
                    metrics["accuracy"],
                    metrics["true_percent"],
                    metrics["pred_percent"],
                    metrics["difference"],
                    metrics["tp"],
                    metrics["fp"],
                    metrics["fn"],
                    metrics["tn"]
                ])

    print(f"\nCSV сохранён: {output_path}")


# ============================================================
# ЗАПУСК
# ============================================================

def main():

    print(f"Устройство: {DEVICE}")
    print(f"Порог: {MODEL_THRESHOLD}")
    print(f"Размер патча: {PATCH_SIZE}")
    print(f"Перекрытие: {OVERLAP}")
    print(f"Шаг: {STRIDE}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    model = load_model()

    image_paths = sorted(
        (DATA_ROOT / "images").glob("*.jpg")
    )

    if len(image_paths) != 15:
        raise RuntimeError(
            f"Ожидалось 15 validation-фотографий, "
            f"найдено {len(image_paths)}"
        )

    results = []

    for image_path in image_paths:

        source_id = image_path.stem

        result = evaluate_image(
            model,
            source_id
        )

        results.append(result)

    print_results(results)

    print_averages(results)

    save_results(results)

    print("\nСравнение завершено.")


if __name__ == "__main__":
    main()
