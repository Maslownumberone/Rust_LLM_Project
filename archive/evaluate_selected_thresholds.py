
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
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "threshold_experiment"
)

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

IMAGE_NAMES = ["09", "10", "13", "15"]

THRESHOLDS = [
    0.3, 0.4, 0.5, 0.6,
    0.7, 0.8, 0.9
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PATCH_SIZE = 512
BATCH_SIZE = 4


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

    image = (
        np.asarray(image, dtype=np.float32) / 255.0
    )

    mask = np.asarray(mask, dtype=np.uint8)
    mask = (mask > 0).astype(np.uint8)

    return image, mask


# ============================================================
# РАЗБИЕНИЕ НА ПАТЧИ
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
# ПРЕДСКАЗАНИЕ ПОЛНОГО ИЗОБРАЖЕНИЯ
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

    tp = np.logical_and(prediction, target).sum()
    fp = np.logical_and(prediction, ~target).sum()
    fn = np.logical_and(~prediction, target).sum()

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
        "pred_percent": float(prediction.mean() * 100),
        "gt_percent": float(target.mean() * 100),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


# ============================================================
# СОХРАНЕНИЕ CSV
# ============================================================

def save_csv(results):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = OUTPUT_DIR / "threshold_results.csv"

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
        writer.writerows(results)

    print(f"\nCSV сохранен: {csv_path}")


# ============================================================
# ВЫВОД РЕЗУЛЬТАТОВ
# ============================================================

def print_image_results(results):

    for image_name in IMAGE_NAMES:

        print("\n" + "=" * 105)
        print(f"ИЗОБРАЖЕНИЕ {image_name}.jpg")
        print("=" * 105)

        for model_name in CHECKPOINTS:

            model_results = [
                item for item in results
                if (
                    item["image"] == image_name + ".jpg"
                    and item["model"] == model_name
                )
            ]

            print(f"\n{model_name}")

            print(
                f"{'Порог':<10}"
                f"{'Dice':<12}"
                f"{'IoU':<12}"
                f"{'Precision':<14}"
                f"{'Recall':<12}"
                f"{'Pred %':<12}"
                f"{'FP':<12}"
            )

            for item in model_results:

                print(
                    f"{item['threshold']:<10.1f}"
                    f"{item['dice']:<12.4f}"
                    f"{item['iou']:<12.4f}"
                    f"{item['precision']:<14.4f}"
                    f"{item['recall']:<12.4f}"
                    f"{item['pred_percent']:<12.2f}"
                    f"{item['fp']:<12}"
                )

            best = max(
                model_results,
                key=lambda item: item["dice"]
            )

            print(
                f"Лучший Dice: {best['dice']:.4f}, "
                f"порог: {best['threshold']:.1f}"
            )


# ============================================================
# СРАВНЕНИЕ МОДЕЛЕЙ НА ЧЕТЫРЁХ ИЗОБРАЖЕНИЯХ
# ============================================================

def print_overall_results(results):

    print("\n" + "=" * 105)
    print("СРЕДНИЕ РЕЗУЛЬТАТЫ ПО ЧЕТЫРЁМ ИЗОБРАЖЕНИЯМ")
    print("=" * 105)

    for model_name in CHECKPOINTS:

        print(f"\n{model_name}")

        print(
            f"{'Порог':<10}"
            f"{'Dice':<12}"
            f"{'IoU':<12}"
            f"{'Precision':<14}"
            f"{'Recall':<12}"
            f"{'Pred %':<12}"
            f"{'FP':<12}"
        )

        for threshold in THRESHOLDS:

            selected = [
                item for item in results
                if (
                    item["model"] == model_name
                    and item["threshold"] == threshold
                )
            ]

            averages = {
                key: np.mean([
                    item[key] for item in selected
                ])
                for key in [
                    "dice",
                    "iou",
                    "precision",
                    "recall",
                    "pred_percent",
                    "fp",
                ]
            }

            print(
                f"{threshold:<10.1f}"
                f"{averages['dice']:<12.4f}"
                f"{averages['iou']:<12.4f}"
                f"{averages['precision']:<14.4f}"
                f"{averages['recall']:<12.4f}"
                f"{averages['pred_percent']:<12.2f}"
                f"{averages['fp']:<12.0f}"
            )


# ============================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():

    print(f"Устройство: {DEVICE}")
    print(f"Проверяемые изображения: {IMAGE_NAMES}")
    print(f"Пороги: {THRESHOLDS}")

    image_dir = DATA_ROOT / "validation" / "images"

    image_files = {
        path.stem: path
        for path in image_dir.glob("*.jpg")
    }

    for name in IMAGE_NAMES:

        if name not in image_files:
            raise FileNotFoundError(
                f"Не найдено изображение {name}.jpg"
            )

    models = {}

    for model_name, checkpoint_path in CHECKPOINTS.items():

        print(f"\nЗагрузка {model_name}...")

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        models[model_name] = load_model(checkpoint_path)

    results = []

    for image_name in IMAGE_NAMES:

        image_path = image_files[image_name]

        mask_path = (
            image_path.parent.parent
            / "masks"
            / f"{image_name}.png"
        )

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        image, target = load_image_and_mask(
            image_path,
            mask_path
        )

        print(f"\nОбработка {image_name}.jpg")

        for model_name, model in models.items():

            probability_map = predict_image(
                model,
                image
            )

            for threshold in THRESHOLDS:

                prediction = (
                    probability_map >= threshold
                )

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

    print_image_results(results)
    print_overall_results(results)
    save_csv(results)

    print("\nЭксперимент завершён.")


if __name__ == "__main__":
    main()
