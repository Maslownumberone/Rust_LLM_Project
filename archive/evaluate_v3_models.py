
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

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"

MODELS = {
    "U-Net v2": "best_unet_v2.pth",
    "Focal Tversky A": "best_unet_v3_a.pth",
    "Focal Tversky B": "best_unet_v3_b.pth"
}

THRESHOLD = 0.60
PATCH_SIZE = 512
IMAGE_SIZE = 2048

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model(checkpoint_name):

    model = UNet().to(DEVICE)

    state_dict = torch.load(
        CHECKPOINT_DIR / checkpoint_name,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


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


def evaluate_model(model, source_paths):

    results = []

    for source_path in source_paths:

        source_id = source_path.stem

        mask_path = (
            DATA_ROOT / "masks" / f"{source_id}.png"
        )

        with Image.open(mask_path) as image:
            original_mask = np.array(
                image.convert("RGB")
            )

        true_mask = np.all(
            original_mask == [61, 245, 61],
            axis=2
        ).astype(np.uint8)

        prediction = np.zeros(
            (IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.uint8
        )

        for patch_index in range(16):

            patch_path = (
                PATCH_ROOT
                / f"{source_id}_{patch_index:02d}.png"
            )

            with Image.open(patch_path) as image:
                patch = np.array(
                    image.convert("RGB")
                ).astype(np.float32) / 255.0

            tensor = torch.from_numpy(
                patch.transpose(2, 0, 1).copy()
            ).unsqueeze(0).to(DEVICE)

            with torch.no_grad():

                probabilities = torch.sigmoid(
                    model(tensor)
                )

            pred = (
                probabilities[0, 0].cpu().numpy()
                >= THRESHOLD
            ).astype(np.uint8)

            row = patch_index // 4
            col = patch_index % 4

            y = row * PATCH_SIZE
            x = col * PATCH_SIZE

            prediction[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ] = pred

        dice, iou, precision, recall = calculate_metrics(
            true_mask,
            prediction
        )

        results.append({
            "name": source_id,
            "dice": dice,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "true_percent": true_mask.mean() * 100,
            "pred_percent": prediction.mean() * 100
        })

    return results


def main():

    print(f"Устройство: {DEVICE}")
    print(f"Порог: {THRESHOLD}")

    source_paths = sorted(
        (DATA_ROOT / "images").glob("*.jpg")
    )

    if len(source_paths) != 15:
        raise RuntimeError(
            f"Ожидалось 15 фотографий, найдено {len(source_paths)}"
        )

    all_results = {}

    for model_name, checkpoint in MODELS.items():

        print("\n" + "=" * 85)
        print(model_name)
        print("=" * 85)

        model = load_model(checkpoint)

        results = evaluate_model(
            model,
            source_paths
        )

        all_results[model_name] = results

        for result in results:

            print(
                f"{result['name']:<5}"
                f"Dice: {result['dice']:.4f}  "
                f"IoU: {result['iou']:.4f}  "
                f"Precision: {result['precision']:.4f}  "
                f"Recall: {result['recall']:.4f}  "
                f"GT: {result['true_percent']:.2f}%  "
                f"Pred: {result['pred_percent']:.2f}%"
            )

        print("\nСРЕДНИЕ ПОКАЗАТЕЛИ")

        for metric in [
            "dice",
            "iou",
            "precision",
            "recall"
        ]:

            average = np.mean([
                result[metric]
                for result in results
            ])

            print(f"{metric}: {average:.4f}")

        del model

        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    print("\nСРАВНЕНИЕ МОДЕЛЕЙ")

    for model_name, results in all_results.items():

        dice = np.mean([
            result["dice"] for result in results
        ])

        iou = np.mean([
            result["iou"] for result in results
        ])

        print(
            f"{model_name:<20}"
            f"Dice: {dice:.4f}  "
            f"IoU: {iou:.4f}"
        )


if __name__ == "__main__":
    main()
