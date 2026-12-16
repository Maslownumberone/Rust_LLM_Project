
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from src.models.unet_resnet34 import UNetResNet34

from src.evaluation.evaluate_resnet34 import (
    PROJECT_ROOT,
    IMAGE_DIR,
    MASK_DIR,
    CHECKPOINT_PATH,
    PATCH_SIZE,
    BATCH_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_image,
    load_mask,
    predict_full_image,
    calculate_metrics,
)


# ============================================================
# CONFIG
# ============================================================

THRESHOLD = 0.55

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "audit_resnet34"
)

# ============================================================
# ERROR MAP
# ============================================================

def create_error_map(image, target, probabilities, threshold):
    prediction = probabilities >= threshold
    target = target.astype(bool)

    tp = prediction & target
    fp = prediction & ~target
    fn = ~prediction & target

    result = image.astype(np.float32).copy()

    # Смешиваем исходное изображение с цветами ошибок.
    result[tp] = (
        result[tp] * 0.35
        + np.array([0, 220, 0]) * 0.65
    )

    result[fp] = (
        result[fp] * 0.35
        + np.array([255, 0, 0]) * 0.65
    )

    result[fn] = (
        result[fn] * 0.35
        + np.array([0, 100, 255]) * 0.65
    )

    return np.clip(result, 0, 255).astype(np.uint8)


# ============================================================
# SAVE AUDIT IMAGE
# ============================================================

def save_audit_image(
    image,
    target,
    probabilities,
    threshold,
    output_path
):
    prediction = probabilities >= threshold

    gt_rgb = np.zeros_like(image)
    gt_rgb[target > 0] = [0, 220, 0]

    pred_rgb = np.zeros_like(image)
    pred_rgb[prediction] = [255, 0, 0]

    error_map = create_error_map(
        image,
        target,
        probabilities,
        threshold
    )

    panels = [
        ("Original", image),
        ("Ground truth", gt_rgb),
        ("Prediction", pred_rgb),
        ("Error map", error_map),
    ]

    width, height = image.shape[1], image.shape[0]

    canvas = Image.new(
        "RGB",
        (width * 2, height * 2 + 100),
        (35, 35, 35)
    )

    draw = ImageDraw.Draw(canvas)

    positions = [
        (0, 40),
        (width, 40),
        (0, height + 80),
        (width, height + 80),
    ]

    for (label, panel), position in zip(
        panels,
        positions
    ):
        draw.text(
            (position[0] + 10, position[1] - 25),
            label,
            fill=(255, 255, 255)
        )

        canvas.paste(
            Image.fromarray(panel),
            position
        )

    draw.text(
        (10, height * 2 + 82),
        "TP = green | FP = red | FN = blue",
        fill=(255, 255, 255)
    )

    canvas.save(output_path)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    visual_dir = OUTPUT_DIR / "images"

    visual_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("RESNET34 ERROR AUDIT")
    print("=" * 60)

    print("Device:", device)
    print("Threshold:", THRESHOLD)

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

    print("Checkpoint epoch:", checkpoint.get("epoch"))

    # --------------------------------------------------------
    # FIND IMAGES
    # --------------------------------------------------------

    image_paths = sorted(
        IMAGE_DIR.glob("*.jpg")
    )

    if not image_paths:
        raise RuntimeError("No validation images found")

    rows = []

    # --------------------------------------------------------
    # EVALUATION AND VISUALIZATION
    # --------------------------------------------------------

    for image_path in tqdm(
        image_paths,
        desc="Auditing images"
    ):

        mask_path = MASK_DIR / f"{image_path.stem}.png"

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        image = load_image(image_path)
        target = load_mask(mask_path)

        if image.shape[:2] != target.shape:
            raise ValueError(
                f"Image/mask mismatch: {image_path.name}"
            )

        probabilities = predict_full_image(
            model,
            image,
            device
        )

        metrics = calculate_metrics(
            probabilities,
            target,
            THRESHOLD
        )

        save_audit_image(
            image,
            target,
            probabilities,
            THRESHOLD,
            visual_dir / f"{image_path.stem}_audit.png"
        )

        rows.append({
            "image": image_path.stem,
            "threshold": THRESHOLD,
            "dice": metrics["dice"],
            "iou": metrics["iou"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
        })

        print(
            f"{image_path.stem}: "
            f"Dice={metrics['dice']:.4f}, "
            f"P={metrics['precision']:.4f}, "
            f"R={metrics['recall']:.4f}"
        )

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    csv_path = OUTPUT_DIR / "audit_metrics.csv"

    with open(
        csv_path,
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

    print("\n" + "=" * 60)
    print("AUDIT FINISHED")
    print("=" * 60)

    print("Images:", len(rows))
    print("CSV:", csv_path)
    print("Visualizations:", visual_dir)


if __name__ == "__main__":
    main()
