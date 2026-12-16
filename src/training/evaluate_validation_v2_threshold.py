
from pathlib import Path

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

THRESHOLD = 0.6
PATCH_SIZE = 512


def calculate_metrics(true_mask, pred_mask):

    tp = np.sum((true_mask == 1) & (pred_mask == 1))
    fp = np.sum((true_mask == 0) & (pred_mask == 1))
    fn = np.sum((true_mask == 1) & (pred_mask == 0))

    eps = 1e-7

    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    return dice, iou, precision, recall


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = UNet().to(device)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    image_dir = DATA_ROOT / "images"
    mask_dir = DATA_ROOT / "masks"

    source_paths = sorted(image_dir.glob("*.jpg"))

    results = []

    for source_path in source_paths:

        source_id = source_path.stem

        original_mask = np.array(
            Image.open(
                mask_dir / f"{source_id}.png"
            ).convert("RGB")
        )

        true_mask = np.all(
            original_mask == [61, 245, 61],
            axis=2
        ).astype(np.uint8)

        prediction = np.zeros(
            (2048, 2048),
            dtype=np.uint8
        )

        for patch_index in range(16):

            patch_name = (
                f"{source_id}_{patch_index:02d}.png"
            )

            patch_path = PATCH_ROOT / patch_name

            image = np.array(
                Image.open(patch_path).convert("RGB")
            ).astype(np.float32) / 255.0

            tensor = torch.from_numpy(
                image.transpose(2, 0, 1)
            ).unsqueeze(0).to(device)

            with torch.no_grad():
                probabilities = torch.sigmoid(
                    model(tensor)
                )

                pred = (
                    probabilities >= THRESHOLD
                ).float()

            pred = pred[0, 0].cpu().numpy().astype(np.uint8)

            row = patch_index // 4
            col = patch_index % 4

            y = row * PATCH_SIZE
            x = col * PATCH_SIZE

            prediction[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] = pred

        metrics = calculate_metrics(
            true_mask,
            prediction
        )

        dice, iou, precision, recall = metrics

        results.append({
            "name": source_id,
            "dice": dice,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "true_percent": true_mask.mean() * 100,
            "pred_percent": prediction.mean() * 100
        })

    results.sort(key=lambda x: x["dice"])

    print("\nКАЧЕСТВО НА ВСЕХ VALIDATION-ФОТОГРАФИЯХ")
    print("=" * 100)

    print(
        f"{'Фото':<10}"
        f"{'Dice':<12}"
        f"{'IoU':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'Эталон %':<12}"
        f"{'Модель %':<12}"
    )

    for r in results:

        print(
            f"{r['name']:<10}"
            f"{r['dice']:<12.4f}"
            f"{r['iou']:<12.4f}"
            f"{r['precision']:<12.4f}"
            f"{r['recall']:<12.4f}"
            f"{r['true_percent']:<12.2f}"
            f"{r['pred_percent']:<12.2f}"
        )

    print("\nСРЕДНИЕ ПОКАЗАТЕЛИ")

    for metric in [
        "dice",
        "iou",
        "precision",
        "recall"
    ]:
        average = np.mean([
            r[metric] for r in results
        ])

        print(f"{metric}: {average:.4f}")


if __name__ == "__main__":
    main()
