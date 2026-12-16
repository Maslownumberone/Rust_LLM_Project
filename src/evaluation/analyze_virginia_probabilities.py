
from pathlib import Path
import csv

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from src.models.unet_resnet34 import UNetResNet34
from src.datasets.dataset_v8 import CorrosionDatasetV8


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_unet_resnet34_normalized.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "virginia_probability_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 8

# Гистограмма вероятностей: 100 интервалов от 0 до 1
NUM_BINS = 100

# Пороги для сравнения
THRESHOLDS = [0.30, 0.40, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90]

IMAGENET_MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

IMAGENET_STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


# ============================================================
# MODEL
# ============================================================

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint не найден: {CHECKPOINT_PATH}"
        )

    print(f"Устройство: {DEVICE}")
    print("Загрузка ResNet34...")

    model = UNetResNet34(
        pretrained=False
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    if any(
        key.startswith("module.")
        for key in state_dict
    ):
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.eval()

    print("Модель загружена.")

    return model


# ============================================================
# CSV
# ============================================================

def save_csv(path, rows, fieldnames=None):

    if not rows and fieldnames is None:
        print(f"Нет данных для {path.name}")
        return

    if fieldnames is None:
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

    print(f"Сохранено: {path.name}")


# ============================================================
# HISTOGRAM AUC
# ============================================================

def calculate_histogram_auc(
    positive_hist,
    negative_hist
):
    """
    Приближённый ROC-AUC по накопленным гистограммам.

    Значение показывает, насколько часто модель
    присваивает случайному пикселю коррозии более
    высокую вероятность, чем случайному фоновому пикселю.
    """

    total_positive = positive_hist.sum()
    total_negative = negative_hist.sum()

    if total_positive == 0 or total_negative == 0:
        return float("nan")

    negative_below = (
        np.cumsum(negative_hist) - negative_hist
    )

    concordant = np.sum(
        positive_hist
        * (
            negative_below
            + 0.5 * negative_hist
        )
    )

    return float(
        concordant
        / (total_positive * total_negative)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("VIRGINIA PROBABILITY DISTRIBUTION ANALYSIS")
    print("=" * 65)

    model = load_model()

    # Только Virginia Train.
    # Virginia Test не используется.
    dataset = CorrosionDatasetV8(
        split="train",
        augment=False,
        source="virginia"
    )

    if len(dataset) == 0:
        raise RuntimeError(
            "Virginia Train не найден. "
            "Проверь source и split в manifest.csv."
        )

    print(
        f"Virginia Train patches: {len(dataset)}"
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda")
    )

    mean = IMAGENET_MEAN.to(DEVICE)
    std = IMAGENET_STD.to(DEVICE)

    # ========================================================
    # GLOBAL ACCUMULATORS
    # ========================================================

    bin_edges = np.linspace(
        0.0,
        1.0,
        NUM_BINS + 1
    )

    bin_centers = (
        bin_edges[:-1] + bin_edges[1:]
    ) / 2

    negative_hist = np.zeros(
        NUM_BINS,
        dtype=np.int64
    )

    positive_hist = np.zeros(
        NUM_BINS,
        dtype=np.int64
    )

    total_negative = 0
    total_positive = 0

    patch_rows = []
    threshold_rows = []

    # Суммарные TP, FP, FN для каждого порога
    threshold_totals = {
        threshold: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
        for threshold in THRESHOLDS
    }

    empty_gt_patches = 0
    positive_gt_patches = 0

    # ========================================================
    # INFERENCE
    # ========================================================

    sample_index = 0

    with torch.inference_mode():

        for batch_index, (images, masks) in enumerate(loader):

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            masks = masks.to(
                DEVICE,
                non_blocking=True
            )

            images_normalized = (
                images - mean
            ) / std

            logits = model(images_normalized)

            probabilities = torch.sigmoid(
                logits
            )

            probabilities = (
                probabilities.cpu().numpy()
            )

            masks = masks.cpu().numpy()

            batch_size = len(images)

            for batch_item in range(batch_size):

                metadata = dataset.samples[
                    sample_index
                ]

                probability = probabilities[
                    batch_item, 0
                ].astype(np.float32, copy=False)

                target = (
                    masks[batch_item, 0] > 0.5
                )

                # ============================================
                # SPLIT PIXELS BY GROUND TRUTH
                # ============================================

                positive_pixels = probability[target]
                negative_pixels = probability[~target]

                positive_count = len(positive_pixels)
                negative_count = len(negative_pixels)

                total_positive += positive_count
                total_negative += negative_count

                if positive_count > 0:
                    positive_gt_patches += 1
                else:
                    empty_gt_patches += 1

                # ============================================
                # HISTOGRAMS
                # ============================================

                if negative_count > 0:

                    hist, _ = np.histogram(
                        negative_pixels,
                        bins=bin_edges
                    )

                    negative_hist += hist

                if positive_count > 0:

                    hist, _ = np.histogram(
                        positive_pixels,
                        bins=bin_edges
                    )

                    positive_hist += hist

                # ============================================
                # PATCH STATISTICS
                # ============================================

                gt_percent = float(
                    target.mean() * 100
                )

                predicted = probability >= 0.55

                row = {

                    "patch": metadata.get(
                        "patch", str(sample_index)
                    ),

                    "original_image": metadata.get(
                        "original_image", ""
                    ),

                    "gt_corrosion_percent": gt_percent,

                    "predicted_corrosion_percent_055": float(
                        predicted.mean() * 100
                    ),

                    "positive_pixels": positive_count,

                    "negative_pixels": negative_count,

                    "mean_probability_background": (
                        float(negative_pixels.mean())
                        if negative_count else float("nan")
                    ),

                    "median_probability_background": (
                        float(np.median(negative_pixels))
                        if negative_count else float("nan")
                    ),

                    "p90_probability_background": (
                        float(np.quantile(negative_pixels, 0.90))
                        if negative_count else float("nan")
                    ),

                    "p95_probability_background": (
                        float(np.quantile(negative_pixels, 0.95))
                        if negative_count else float("nan")
                    ),

                    "mean_probability_corrosion": (
                        float(positive_pixels.mean())
                        if positive_count else float("nan")
                    ),

                    "median_probability_corrosion": (
                        float(np.median(positive_pixels))
                        if positive_count else float("nan")
                    ),

                    "p10_probability_corrosion": (
                        float(np.quantile(positive_pixels, 0.10))
                        if positive_count else float("nan")
                    ),

                    "p05_probability_corrosion": (
                        float(np.quantile(positive_pixels, 0.05))
                        if positive_count else float("nan")
                    ),

                }

                patch_rows.append(row)

                # ============================================
                # THRESHOLD METRICS
                # ============================================

                for threshold in THRESHOLDS:

                    prediction = (
                        probability >= threshold
                    )

                    tp = int(
                        np.logical_and(
                            prediction,
                            target
                        ).sum()
                    )

                    fp = int(
                        np.logical_and(
                            prediction,
                            ~target
                        ).sum()
                    )

                    fn = int(
                        np.logical_and(
                            ~prediction,
                            target
                        ).sum()
                    )

                    totals = threshold_totals[threshold]

                    totals["tp"] += tp
                    totals["fp"] += fp
                    totals["fn"] += fn

                sample_index += 1

            # Освобождение временной памяти
            del images_normalized
            del logits
            del probabilities
            del images
            del masks

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

            print(
                f"\rОбработано: {sample_index}/{len(dataset)}",
                end=""
            )

    print("\nИнференс завершён.")

    # ========================================================
    # GLOBAL DISTRIBUTION
    # ========================================================

    auc = calculate_histogram_auc(
        positive_hist,
        negative_hist
    )

    negative_mean = (
        np.sum(negative_hist * bin_centers)
        / max(negative_hist.sum(), 1)
    )

    positive_mean = (
        np.sum(positive_hist * bin_centers)
        / max(positive_hist.sum(), 1)
    )

    distribution_rows = []

    for index in range(NUM_BINS):

        distribution_rows.append({

            "bin_start": float(bin_edges[index]),

            "bin_end": float(bin_edges[index + 1]),

            "bin_center": float(bin_centers[index]),

            "background_pixels": int(
                negative_hist[index]
            ),

            "corrosion_pixels": int(
                positive_hist[index]
            ),

            "background_fraction": float(
                negative_hist[index]
                / max(negative_hist.sum(), 1)
            ),

            "corrosion_fraction": float(
                positive_hist[index]
                / max(positive_hist.sum(), 1)
            ),

        })

    save_csv(
        OUTPUT_DIR / "probability_distribution.csv",
        distribution_rows
    )

    # ========================================================
    # THRESHOLD SUMMARY
    # ========================================================

    for threshold, values in threshold_totals.items():

        tp = values["tp"]
        fp = values["fp"]
        fn = values["fn"]

        dice = (
            2 * tp
            / (2 * tp + fp + fn + 1e-8)
        )

        precision = (
            tp
            / (tp + fp + 1e-8)
        )

        recall = (
            tp
            / (tp + fn + 1e-8)
        )

        threshold_rows.append({

            "threshold": threshold,

            "tp": tp,
            "fp": fp,
            "fn": fn,

            "dice": float(dice),

            "precision": float(precision),

            "recall": float(recall),

            "predicted_corrosion_percent": float(
                (tp + fp)
                / (total_positive + total_negative)
                * 100
            ),

        })

    save_csv(
        OUTPUT_DIR / "threshold_metrics.csv",
        threshold_rows
    )

    # ========================================================
    # PATCH STATISTICS
    # ========================================================

    save_csv(
        OUTPUT_DIR / "patch_probability_stats.csv",
        patch_rows
    )

    # ========================================================
    # GLOBAL SUMMARY
    # ========================================================

    summary = {

        "source": "virginia",

        "split": "train",

        "patches": len(dataset),

        "patches_with_corrosion": positive_gt_patches,

        "patches_without_corrosion": empty_gt_patches,

        "background_pixels": int(total_negative),

        "corrosion_pixels": int(total_positive),

        "background_mean_probability": float(
            negative_mean
        ),

        "corrosion_mean_probability": float(
            positive_mean
        ),

        "histogram_roc_auc": auc,

        "threshold_055_dice": next(
            row["dice"]
            for row in threshold_rows
            if row["threshold"] == 0.55
        ),

        "threshold_055_precision": next(
            row["precision"]
            for row in threshold_rows
            if row["threshold"] == 0.55
        ),

        "threshold_055_recall": next(
            row["recall"]
            for row in threshold_rows
            if row["threshold"] == 0.55
        ),

    }

    save_csv(
        OUTPUT_DIR / "summary.csv",
        [summary]
    )

    # ========================================================
    # PLOT 1: DISTRIBUTION
    # ========================================================

    negative_density = (
        negative_hist
        / max(negative_hist.sum(), 1)
    )

    positive_density = (
        positive_hist
        / max(positive_hist.sum(), 1)
    )

    plt.figure(figsize=(12, 6))

    plt.plot(
        bin_centers,
        negative_density,
        label="Background (GT=0)",
        linewidth=2
    )

    plt.plot(
        bin_centers,
        positive_density,
        label="Corrosion (GT=1)",
        linewidth=2
    )

    plt.axvline(
        0.55,
        linestyle="--",
        label="Current threshold 0.55"
    )

    plt.xlabel("Predicted probability")
    plt.ylabel("Fraction of pixels")

    plt.title(
        f"Virginia Train Probability Distribution | "
        f"Histogram AUC={auc:.4f}"
    )

    plt.legend()
    plt.grid(alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "probability_distribution.png",
        dpi=180
    )

    plt.close()

    # ========================================================
    # PLOT 2: LOG DISTRIBUTION
    # ========================================================

    plt.figure(figsize=(12, 6))

    plt.plot(
        bin_centers,
        negative_hist,
        label="Background (GT=0)",
        linewidth=2
    )

    plt.plot(
        bin_centers,
        positive_hist,
        label="Corrosion (GT=1)",
        linewidth=2
    )

    plt.yscale("log")

    plt.xlabel("Predicted probability")
    plt.ylabel("Number of pixels (log scale)")

    plt.title(
        "Virginia Train Probability Distribution — Log Scale"
    )

    plt.legend()
    plt.grid(alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "probability_distribution_log.png",
        dpi=180
    )

    plt.close()

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 65)
    print("VIRGINIA PROBABILITY ANALYSIS SUMMARY")
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nThreshold comparison:")

    for row in threshold_rows:

        print(
            f"Threshold={row['threshold']:.2f} | "
            f"Dice={row['dice']:.4f} | "
            f"Precision={row['precision']:.4f} | "
            f"Recall={row['recall']:.4f}"
        )

    print("\nРезультаты сохранены:")
    print(OUTPUT_DIR)

    print("\nАнализ успешно завершён.")


if __name__ == "__main__":
    main()
