
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from src.models.unet_resnet34 import UNetResNet34


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
)

IMAGE_DIR = DATASET_ROOT / "validation" / "images"
MASK_DIR = DATASET_ROOT / "validation" / "masks"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_unet_resnet34_normalized.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "evaluation_resnet34"
)

PATCH_SIZE = 512
BATCH_SIZE = 8

THRESHOLDS = np.round(
    np.arange(0.30, 0.901, 0.05),
    2
)

IMAGENET_MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    dtype=torch.float32
).view(1, 3, 1, 1)

IMAGENET_STD = torch.tensor(
    [0.229, 0.224, 0.225],
    dtype=torch.float32
).view(1, 3, 1, 1)


# ============================================================
# IMAGE AND MASK LOADING
# ============================================================

def load_image(path):
    with Image.open(path) as source:
        return np.asarray(
            source.convert("RGB"),
            dtype=np.uint8
        )


def load_mask(path):
    with Image.open(path) as source:
        mask = np.asarray(
            source.convert("RGB"),
            dtype=np.uint8
        )

    corrosion = np.all(
        mask == np.array([61, 245, 61], dtype=np.uint8),
        axis=2
    )

    return corrosion.astype(np.uint8)


# ============================================================
# IMAGE PATCHES
# ============================================================

def extract_patches(image):
    height, width = image.shape[:2]

    patches = []
    positions = []

    for y in range(0, height, PATCH_SIZE):
        for x in range(0, width, PATCH_SIZE):

            patch = image[
                y:min(y + PATCH_SIZE, height),
                x:min(x + PATCH_SIZE, width)
            ]

            pad_bottom = PATCH_SIZE - patch.shape[0]
            pad_right = PATCH_SIZE - patch.shape[1]

            if pad_bottom > 0 or pad_right > 0:
                patch = np.pad(
                    patch,
                    (
                        (0, pad_bottom),
                        (0, pad_right),
                        (0, 0)
                    ),
                    mode="edge"
                )

            patches.append(patch)
            positions.append((y, x))

    return patches, positions


# ============================================================
# MODEL INFERENCE
# ============================================================

@torch.inference_mode()
def predict_full_image(model, image, device):
    height, width = image.shape[:2]

    patches, positions = extract_patches(image)

    probability_map = np.zeros(
        (height, width),
        dtype=np.float32
    )

    for start in range(0, len(patches), BATCH_SIZE):

        batch_patches = patches[
            start:start + BATCH_SIZE
        ]

        batch_positions = positions[
            start:start + BATCH_SIZE
        ]

        batch = np.stack(batch_patches)

        batch = batch.astype(np.float32) / 255.0

        batch = torch.from_numpy(
            batch.transpose(0, 3, 1, 2).copy()
        ).to(device)

        mean = IMAGENET_MEAN.to(device)
        std = IMAGENET_STD.to(device)

        batch = (batch - mean) / std

        logits = model(batch)

        probabilities = torch.sigmoid(logits)

        probabilities = (
            probabilities[:, 0]
            .cpu()
            .numpy()
        )

        for probability, (y, x) in zip(
            probabilities,
            batch_positions
        ):

            valid_height = min(
                PATCH_SIZE,
                height - y
            )

            valid_width = min(
                PATCH_SIZE,
                width - x
            )

            probability_map[
                y:y + valid_height,
                x:x + valid_width
            ] = probability[
                :valid_height,
                :valid_width
            ]

    return probability_map


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(probabilities, target, threshold):
    prediction = probabilities >= threshold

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
        2.0 * tp + eps
    ) / (
        2.0 * tp + fp + fn + eps
    )

    iou = (
        tp + eps
    ) / (
        tp + fp + fn + eps
    )

    precision = (
        tp + eps
    ) / (
        tp + fp + eps
    )

    recall = (
        tp + eps
    ) / (
        tp + fn + eps
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn)
    }


# ============================================================
# VISUALIZATION
# ============================================================

def save_visualization(image, target, probabilities, threshold, path):
    prediction = probabilities >= threshold

    image_pil = Image.fromarray(image).convert("RGB")

    target_rgb = np.zeros_like(image)
    target_rgb[target > 0] = [0, 255, 0]

    prediction_rgb = np.zeros_like(image)
    prediction_rgb[prediction] = [255, 0, 0]

    overlay = image.astype(np.float32).copy()

    overlay[target > 0] = (
        overlay[target > 0] * 0.45
        + np.array([0, 255, 0]) * 0.55
    )

    overlay[prediction] = (
        overlay[prediction] * 0.45
        + np.array([255, 0, 0]) * 0.55
    )

    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)

    panels = [
        image_pil,
        Image.fromarray(target_rgb),
        Image.fromarray(prediction_rgb),
        Image.fromarray(overlay)
    ]

    width, height = image_pil.size

    labels = [
        "Original",
        "Ground truth (green)",
        "Prediction (red)",
        "Overlay"
    ]

    canvas = Image.new(
        "RGB",
        (width * 2, height * 2 + 80),
        (35, 35, 35)
    )

    draw = ImageDraw.Draw(canvas)

    positions = [
        (0, 40),
        (width, 40),
        (0, height + 80),
        (width, height + 80)
    ]

    for panel, label, position in zip(
        panels,
        labels,
        positions
    ):
        canvas.paste(panel, position)

        draw.text(
            (position[0] + 10, position[1] - 25),
            label,
            fill=(255, 255, 255)
        )

    canvas.save(path)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    visual_dir = OUTPUT_DIR / "visualizations"

    visual_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(IMAGE_DIR)

    if not MASK_DIR.exists():
        raise FileNotFoundError(MASK_DIR)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("RESNET34 FULL IMAGE EVALUATION")
    print("=" * 60)

    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model = UNetResNet34(
        pretrained=False
    ).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Checkpoint:", CHECKPOINT_PATH)
    print("Checkpoint epoch:", checkpoint.get("epoch"))
    print("Checkpoint val loss:", checkpoint.get("val_loss"))

    # --------------------------------------------------------
    # FIND IMAGES
    # --------------------------------------------------------

    image_paths = sorted(
        IMAGE_DIR.glob("*.jpg")
    )

    if not image_paths:
        raise RuntimeError(
            f"No JPG images found in {IMAGE_DIR}"
        )

    print("Validation images:", len(image_paths))

    image_data = []

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    for image_path in tqdm(
        image_paths,
        desc="Full image inference"
    ):

        mask_path = (
            MASK_DIR / f"{image_path.stem}.png"
        )

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        image = load_image(image_path)
        target = load_mask(mask_path)

        if image.shape[:2] != target.shape:
            raise ValueError(
                f"Image/mask size mismatch: {image_path.name}"
            )

        probabilities = predict_full_image(
            model,
            image,
            device
        )

        image_data.append({
            "name": image_path.stem,
            "image": image,
            "target": target,
            "probabilities": probabilities
        })

    # --------------------------------------------------------
    # THRESHOLD EVALUATION
    # --------------------------------------------------------

    detailed_rows = []
    summary_rows = []

    best_threshold = None
    best_dice = -1.0

    for threshold in THRESHOLDS:

        image_metrics = []

        total_tp = 0
        total_fp = 0
        total_fn = 0

        for item in image_data:

            metrics = calculate_metrics(
                item["probabilities"],
                item["target"],
                float(threshold)
            )

            image_metrics.append(metrics)

            total_tp += metrics["tp"]
            total_fp += metrics["fp"]
            total_fn += metrics["fn"]

            detailed_rows.append({
                "image": item["name"],
                "threshold": float(threshold),
                "dice": metrics["dice"],
                "iou": metrics["iou"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"]
            })

        macro = {
            metric: float(np.mean([
                item[metric]
                for item in image_metrics
            ]))
            for metric in [
                "dice",
                "iou",
                "precision",
                "recall"
            ]
        }

        micro = calculate_metrics_from_counts(
            total_tp,
            total_fp,
            total_fn
        )

        summary_rows.append({
            "threshold": float(threshold),

            "macro_dice": macro["dice"],
            "macro_iou": macro["iou"],
            "macro_precision": macro["precision"],
            "macro_recall": macro["recall"],

            "micro_dice": micro["dice"],
            "micro_iou": micro["iou"],
            "micro_precision": micro["precision"],
            "micro_recall": micro["recall"],

            "precision_recall_gap": abs(
                macro["precision"] - macro["recall"]
            )
        })

        print(
            f"Threshold {threshold:.2f} | "
            f"Macro Dice: {macro['dice']:.4f} | "
            f"P: {macro['precision']:.4f} | "
            f"R: {macro['recall']:.4f}"
        )

        if macro["dice"] > best_dice:
            best_dice = macro["dice"]
            best_threshold = float(threshold)

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    def save_csv(path, rows):
        with open(
            path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(rows)

    save_csv(
        OUTPUT_DIR / "threshold_summary.csv",
        summary_rows
    )

    save_csv(
        OUTPUT_DIR / "per_image_metrics.csv",
        detailed_rows
    )

    # --------------------------------------------------------
    # BEST THRESHOLD VISUALIZATIONS
    # --------------------------------------------------------

    for item in image_data:

        save_visualization(
            item["image"],
            item["target"],
            item["probabilities"],
            best_threshold,
            visual_dir / f"{item['name']}.png"
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    best_result = next(
        row for row in summary_rows
        if row["threshold"] == best_threshold
    )

    print("\n" + "=" * 60)
    print("EVALUATION FINISHED")
    print("=" * 60)

    print("Best threshold by macro Dice:", best_threshold)

    for key, value in best_result.items():
        print(f"{key}: {value:.4f}")

    print("\nResults saved to:", OUTPUT_DIR)
    print("Visualizations:", visual_dir)


def calculate_metrics_from_counts(tp, fp, fn):
    eps = 1e-7

    return {
        "dice": (2 * tp + eps) / (
            2 * tp + fp + fn + eps
        ),
        "iou": (tp + eps) / (
            tp + fp + fn + eps
        ),
        "precision": (tp + eps) / (
            tp + fp + eps
        ),
        "recall": (tp + eps) / (
            tp + fn + eps
        )
    }


if __name__ == "__main__":
    main()
