
from pathlib import Path
import csv
import heapq
import gc

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from src.models.unet_resnet34 import UNetResNet34
from src.datasets.dataset_v8 import CorrosionDatasetV8


# ============================================================
# CONFIGURATION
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
    / "virginia_hard_examples"
)

NEGATIVE_DIR = OUTPUT_DIR / "hard_negatives"
POSITIVE_DIR = OUTPUT_DIR / "hard_positives"

NEGATIVE_DIR.mkdir(parents=True, exist_ok=True)
POSITIVE_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 8

# Текущий рабочий порог
PREDICTION_THRESHOLD = 0.55

# Порог высокой уверенности
HIGH_CONFIDENCE_THRESHOLD = 0.80

# ------------------------------------------------------------
# HARD NEGATIVE CRITERIA
# ------------------------------------------------------------

# GT содержит не более 0.5% коррозии
NEGATIVE_MAX_GT_PERCENT = 0.5

# Модель предсказывает не менее 20% изображения как коррозию
NEGATIVE_MIN_PREDICTED_PERCENT = 20.0

# ------------------------------------------------------------
# HARD POSITIVE CRITERIA
# ------------------------------------------------------------

# В GT должно быть минимум 1% коррозии
POSITIVE_MIN_GT_PERCENT = 1.0

# Recall не более 50%
POSITIVE_MAX_RECALL = 0.50

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

# Сохраняем до 100 изображений каждого типа
MAX_NEGATIVE_VISUALIZATIONS = 100
MAX_POSITIVE_VISUALIZATIONS = 100

IMAGENET_MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

IMAGENET_STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint не найден:\n{CHECKPOINT_PATH}"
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
# METRICS
# ============================================================

def calculate_metrics(
    probability,
    target
):

    prediction = (
        probability >= PREDICTION_THRESHOLD
    )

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

    tn = np.logical_and(
        ~prediction,
        ~target
    ).sum()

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

    iou = (
        tp
        / (tp + fp + fn + 1e-8)
    )

    high_confidence_fp = (
        (~target)
        & (
            probability >= HIGH_CONFIDENCE_THRESHOLD
        )
    ).sum()

    return {

        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),

        "dice": float(dice),
        "iou": float(iou),

        "precision": float(precision),
        "recall": float(recall),

        "high_confidence_fp_pixels": int(
            high_confidence_fp
        ),

        "gt_corrosion_percent": float(
            target.mean() * 100
        ),

        "predicted_corrosion_percent": float(
            prediction.mean() * 100
        ),

        "mean_probability_background": float(
            probability[~target].mean()
        ) if (~target).any() else 0.0,

        "mean_probability_corrosion": float(
            probability[target].mean()
        ) if target.any() else 0.0,

    }


# ============================================================
# EXAMPLE SELECTION
# ============================================================

def is_hard_negative(metrics):

    return (
        metrics["gt_corrosion_percent"]
        <= NEGATIVE_MAX_GT_PERCENT

        and

        metrics["predicted_corrosion_percent"]
        >= NEGATIVE_MIN_PREDICTED_PERCENT
    )


def is_hard_positive(metrics):

    return (
        metrics["gt_corrosion_percent"]
        >= POSITIVE_MIN_GT_PERCENT

        and

        metrics["recall"]
        <= POSITIVE_MAX_RECALL
    )


# ============================================================
# CSV
# ============================================================

def save_csv(path, rows):

    if not rows:
        print(f"Нет данных для {path.name}")
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Сохранено: {path.name}")


# ============================================================
# VISUALIZATION
# ============================================================

def save_visualization(
    image,
    target,
    probability,
    metadata,
    metrics,
    category,
    rank
):

    prediction = (
        probability >= PREDICTION_THRESHOLD
    )

    tp = prediction & target
    fp = prediction & ~target
    fn = ~prediction & target

    error_map = np.zeros(
        (*target.shape, 3),
        dtype=np.uint8
    )

    error_map[tp] = [0, 220, 0]
    error_map[fp] = [255, 0, 0]
    error_map[fn] = [0, 100, 255]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 11)
    )

    patch_name = metadata.get(
        "patch",
        "unknown"
    )

    original_image = metadata.get(
        "original_image",
        ""
    )

    fig.suptitle(
        f"{category} #{rank} | {patch_name} | "
        f"GT={metrics['gt_corrosion_percent']:.2f}% | "
        f"Pred={metrics['predicted_corrosion_percent']:.2f}% | "
        f"Recall={metrics['recall']:.3f}",
        fontsize=13
    )

    # Original
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Original")

    # Ground Truth
    axes[0, 1].imshow(
        target,
        cmap="gray"
    )
    axes[0, 1].set_title("Ground Truth")

    # Probability
    heatmap = axes[0, 2].imshow(
        probability,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[0, 2].set_title("Probability map")

    fig.colorbar(
        heatmap,
        ax=axes[0, 2],
        fraction=0.046
    )

    # Prediction
    axes[1, 0].imshow(
        prediction,
        cmap="gray"
    )
    axes[1, 0].set_title(
        f"Prediction: {PREDICTION_THRESHOLD}"
    )

    # Error map
    axes[1, 1].imshow(error_map)
    axes[1, 1].set_title(
        "TP green / FP red / FN blue"
    )

    # Overlay
    axes[1, 2].imshow(image)
    axes[1, 2].imshow(
        np.ma.masked_where(
            ~fp,
            fp
        ),
        cmap="Reds",
        alpha=0.65
    )
    axes[1, 2].set_title("False positives")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()

    safe_name = (
        f"{rank:03d}_"
        f"{Path(str(patch_name)).stem}.png"
    )

    if category == "hard_negative":
        output_path = NEGATIVE_DIR / safe_name
    else:
        output_path = POSITIVE_DIR / safe_name

    plt.savefig(
        output_path,
        dpi=130,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# HEAP HELPERS
# ============================================================

def add_to_heap(
    heap,
    score,
    counter,
    candidate,
    limit
):

    entry = (
        float(score),
        int(counter),
        candidate
    )

    if len(heap) < limit:

        heapq.heappush(
            heap,
            entry
        )

    elif score > heap[0][0]:

        heapq.heapreplace(
            heap,
            entry
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("VIRGINIA HARD EXAMPLE SELECTION")
    print("=" * 65)

    model = load_model()

    # Только Virginia Train.
    # Validation и Test не используются.
    dataset = CorrosionDatasetV8(
        split="train",
        augment=False,
        source="virginia"
    )

    if len(dataset) == 0:
        raise RuntimeError(
            "Virginia Train не найден."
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

    negative_rows = []
    positive_rows = []

    negative_heap = []
    positive_heap = []

    counter = 0

    # ========================================================
    # INFERENCE
    # ========================================================

    with torch.inference_mode():

        sample_index = 0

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
            ).cpu().numpy()

            images_np = images.cpu().numpy()
            masks_np = masks.cpu().numpy()

            for batch_item in range(len(images_np)):

                metadata = dict(
                    dataset.samples[sample_index]
                )

                image = np.transpose(
                    images_np[batch_item],
                    (1, 2, 0)
                ).copy()

                target = (
                    masks_np[batch_item, 0] > 0.5
                )

                probability = probabilities[
                    batch_item, 0
                ].copy()

                metrics = calculate_metrics(
                    probability,
                    target
                )

                base_row = {

                    "patch": metadata.get(
                        "patch", str(sample_index)
                    ),

                    "source": metadata.get(
                        "source", "virginia"
                    ),

                    "original_image": metadata.get(
                        "original_image", ""
                    ),

                    "x": metadata.get("x", ""),
                    "y": metadata.get("y", ""),

                    **metrics,

                }

                # ============================================
                # HARD NEGATIVES
                # ============================================

                if is_hard_negative(metrics):

                    negative_rows.append(
                        base_row.copy()
                    )

                    # Чем больше FP, тем выше приоритет.
                    # Дополнительно учитываем уверенные FP.
                    negative_score = (
                        metrics["fp"]
                        + 2.0
                        * metrics["high_confidence_fp_pixels"]
                    )

                    candidate = {

                        "image": image.copy(),

                        "target": target.copy(),

                        "probability": probability.copy(),

                        "metadata": metadata.copy(),

                        "metrics": metrics.copy(),

                    }

                    add_to_heap(
                        negative_heap,
                        negative_score,
                        counter,
                        candidate,
                        MAX_NEGATIVE_VISUALIZATIONS
                    )

                # ============================================
                # HARD POSITIVES
                # ============================================

                if is_hard_positive(metrics):

                    positive_rows.append(
                        base_row.copy()
                    )

                    # Приоритет:
                    # много пропущенных пикселей,
                    # низкая вероятность на GT-коррозии.
                    positive_score = (
                        metrics["fn"]
                        * (
                            1.0
                            - metrics["mean_probability_corrosion"]
                        )
                    )

                    candidate = {

                        "image": image.copy(),

                        "target": target.copy(),

                        "probability": probability.copy(),

                        "metadata": metadata.copy(),

                        "metrics": metrics.copy(),

                    }

                    add_to_heap(
                        positive_heap,
                        positive_score,
                        counter,
                        candidate,
                        MAX_POSITIVE_VISUALIZATIONS
                    )

                counter += 1
                sample_index += 1

            # Освобождение памяти
            del images_normalized
            del logits
            del probabilities
            del images
            del masks

            del images_np
            del masks_np

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

            if batch_index % 50 == 0:
                gc.collect()

            print(
                f"\rОбработано: {sample_index}/{len(dataset)}",
                end=""
            )

    print("\nОтбор завершён.")

    # ========================================================
    # SAVE CSV
    # ========================================================

    negative_rows.sort(
        key=lambda row: (
            row["fp"]
            + 2 * row["high_confidence_fp_pixels"]
        ),
        reverse=True
    )

    positive_rows.sort(
        key=lambda row: (
            row["fn"]
            * (
                1 - row["mean_probability_corrosion"]
            )
        ),
        reverse=True
    )

    save_csv(
        OUTPUT_DIR / "hard_negatives.csv",
        negative_rows
    )

    save_csv(
        OUTPUT_DIR / "hard_positives.csv",
        positive_rows
    )

    # ========================================================
    # SAVE TOP VISUALIZATIONS
    # ========================================================

    selected_negatives = sorted(
        negative_heap,
        key=lambda entry: entry[0],
        reverse=True
    )

    selected_positives = sorted(
        positive_heap,
        key=lambda entry: entry[0],
        reverse=True
    )

    print(
        f"\nHard Negatives visualizations: "
        f"{len(selected_negatives)}"
    )

    for rank, entry in enumerate(
        selected_negatives,
        start=1
    ):

        item = entry[2]

        save_visualization(
            item["image"],
            item["target"],
            item["probability"],
            item["metadata"],
            item["metrics"],
            "hard_negative",
            rank
        )

    print(
        f"Hard Positives visualizations: "
        f"{len(selected_positives)}"
    )

    for rank, entry in enumerate(
        selected_positives,
        start=1
    ):

        item = entry[2]

        save_visualization(
            item["image"],
            item["target"],
            item["probability"],
            item["metadata"],
            item["metrics"],
            "hard_positive",
            rank
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = {

        "source": "virginia",

        "split": "train",

        "total_patches": len(dataset),

        "hard_negative_count": len(negative_rows),

        "hard_positive_count": len(positive_rows),

        "negative_max_gt_percent":
            NEGATIVE_MAX_GT_PERCENT,

        "negative_min_predicted_percent":
            NEGATIVE_MIN_PREDICTED_PERCENT,

        "positive_min_gt_percent":
            POSITIVE_MIN_GT_PERCENT,

        "positive_max_recall":
            POSITIVE_MAX_RECALL,

        "prediction_threshold":
            PREDICTION_THRESHOLD,

        "high_confidence_threshold":
            HIGH_CONFIDENCE_THRESHOLD,

    }

    save_csv(
        OUTPUT_DIR / "selection_summary.csv",
        [summary]
    )

    print("\n" + "=" * 65)
    print("SELECTION SUMMARY")
    print("=" * 65)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nРезультаты:")
    print(OUTPUT_DIR)

    print("\nОтбор Hard Examples успешно завершён.")


if __name__ == "__main__":
    main()
