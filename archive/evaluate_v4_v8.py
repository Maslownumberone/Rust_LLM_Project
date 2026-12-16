
from pathlib import Path
import csv

import numpy as np
import torch
from PIL import Image

from src.models.unet import UNet


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
)

CHECKPOINTS = {
    "V4": PROJECT_ROOT / "models/checkpoints/best_unet_v4.pth",
    "V8": PROJECT_ROOT / "models/checkpoints/best_unet_v8.pth",
}

THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]

PATCH_SIZE = 512
BATCH_SIZE = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation_v8"


def load_model(path):

    model = UNet().to(DEVICE)

    checkpoint = torch.load(
        path,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    return model


def load_image_and_mask(image_path, mask_path):

    with Image.open(image_path) as source:
        image = np.asarray(
            source.convert("RGB"),
            dtype=np.float32
        ) / 255.0

    with Image.open(mask_path) as source:
        mask = np.asarray(
            source.convert("RGB"),
            dtype=np.uint8
        )

    target = np.all(
        mask == np.array([61, 245, 61]),
        axis=2
    ).astype(np.uint8)

    return image, target


def predict_image(model, image):

    height, width, _ = image.shape

    if height % PATCH_SIZE != 0 or width % PATCH_SIZE != 0:
        raise ValueError(
            f"Неподходящий размер изображения: {width}x{height}"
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

    patches = np.asarray(patches, dtype=np.float32)

    predictions = []

    with torch.inference_mode():

        for start in range(0, len(patches), BATCH_SIZE):

            batch = torch.from_numpy(
                patches[start:start + BATCH_SIZE]
            ).to(DEVICE)

            logits = model(batch)

            probabilities = torch.sigmoid(logits)

            predictions.append(
                probabilities.squeeze(1).cpu().numpy()
            )

    predictions = np.concatenate(predictions, axis=0)

    probability_map = np.zeros(
        (height, width),
        dtype=np.float32
    )

    index = 0

    for y in range(0, height, PATCH_SIZE):
        for x in range(0, width, PATCH_SIZE):

            probability_map[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] = predictions[index]

            index += 1

    return probability_map


def calculate_metrics(prediction, target):

    prediction = prediction.astype(bool)
    target = target.astype(bool)

    tp = np.logical_and(prediction, target).sum()
    fp = np.logical_and(prediction, ~target).sum()
    fn = np.logical_and(~prediction, target).sum()

    eps = 1e-7

    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "pred_percent": float(prediction.mean() * 100),
        "gt_percent": float(target.mean() * 100),
    }


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_dir = DATA_ROOT / "validation" / "images"

    image_files = sorted(image_dir.glob("*.jpg"))

    if len(image_files) != 15:
        raise RuntimeError(
            f"Ожидалось 15 фотографий, найдено {len(image_files)}"
        )

    summary_rows = []
    per_image_rows = []

    for model_name, checkpoint_path in CHECKPOINTS.items():

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        print("\n" + "=" * 65)
        print(f"ОЦЕНКА МОДЕЛИ {model_name}")
        print("=" * 65)

        model = load_model(checkpoint_path)

        results = {threshold: [] for threshold in THRESHOLDS}

        for image_path in image_files:

            mask_path = (
                image_dir.parent
                / "masks"
                / f"{image_path.stem}.png"
            )

            image, target = load_image_and_mask(
                image_path,
                mask_path
            )

            probability_map = predict_image(model, image)

            for threshold in THRESHOLDS:

                prediction = probability_map >= threshold

                metrics = calculate_metrics(
                    prediction,
                    target
                )

                results[threshold].append(metrics)

                per_image_rows.append({
                    "model": model_name,
                    "image": image_path.name,
                    "threshold": threshold,
                    **metrics
                })

            print(f"Обработано: {image_path.name}")

        print("\nРЕЗУЛЬТАТЫ", model_name)
        print(
            f"{'Порог':<10}"
            f"{'Dice':<12}"
            f"{'IoU':<12}"
            f"{'Precision':<14}"
            f"{'Recall':<12}"
            f"{'GT %':<12}"
            f"{'Pred %':<12}"
        )

        for threshold in THRESHOLDS:

            metrics_list = results[threshold]

            averages = {
                key: float(np.mean([
                    item[key] for item in metrics_list
                ]))
                for key in [
                    "dice",
                    "iou",
                    "precision",
                    "recall",
                    "gt_percent",
                    "pred_percent",
                ]
            }

            summary_rows.append({
                "model": model_name,
                "threshold": threshold,
                **averages
            })

            print(
                f"{threshold:<10.2f}"
                f"{averages['dice']:<12.4f}"
                f"{averages['iou']:<12.4f}"
                f"{averages['precision']:<14.4f}"
                f"{averages['recall']:<12.4f}"
                f"{averages['gt_percent']:<12.2f}"
                f"{averages['pred_percent']:<12.2f}"
            )

        del model

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    with open(
        OUTPUT_DIR / "summary_v8.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        fields = [
            "model",
            "threshold",
            "dice",
            "iou",
            "precision",
            "recall",
            "gt_percent",
            "pred_percent",
        ]

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    with open(
        OUTPUT_DIR / "per_image_v8.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        fields = [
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

        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_image_rows)

    print("\nОценка завершена.")
    print(f"Результаты: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
