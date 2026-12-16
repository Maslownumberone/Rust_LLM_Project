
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
from scipy import ndimage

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
    / "audit_train_errors"
)

VISUAL_DIR = OUTPUT_DIR / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 8

# Порог бинарной классификации
PREDICTION_THRESHOLD = 0.55

# Порог уверенного ложного срабатывания
HIGH_CONFIDENCE_THRESHOLD = 0.80

# Минимальная площадь FP-компоненты
MIN_COMPONENT_AREA = 64

# Максимальное число сохраняемых визуализаций
TOP_VISUALIZATIONS = 50

# ImageNet normalization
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

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    # Удаляем префикс DataParallel, если он присутствует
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

    print("Модель успешно загружена.")

    return model


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(prediction, target):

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

    dice = (
        2 * tp
        / (2 * tp + fp + fn + 1e-8)
    )

    iou = (
        tp
        / (tp + fp + fn + 1e-8)
    )

    precision = (
        tp
        / (tp + fp + 1e-8)
    )

    recall = (
        tp
        / (tp + fn + 1e-8)
    )

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
    }


# ============================================================
# FALSE POSITIVE COMPONENTS
# ============================================================

def find_fp_components(
    fp_mask,
    probability
):

    structure = np.ones(
        (3, 3),
        dtype=np.uint8
    )

    labels, count = ndimage.label(
        fp_mask,
        structure=structure
    )

    components = []

    for component_id in range(1, count + 1):

        component = labels == component_id

        area = int(component.sum())

        if area < MIN_COMPONENT_AREA:
            continue

        ys, xs = np.where(component)

        values = probability[component]

        components.append({

            "area": area,

            "x_min": int(xs.min()),
            "y_min": int(ys.min()),

            "x_max": int(xs.max()),
            "y_max": int(ys.max()),

            "mean_probability": float(
                values.mean()
            ),

            "max_probability": float(
                values.max()
            ),

            "high_confidence_pixels": int(
                (
                    values >= HIGH_CONFIDENCE_THRESHOLD
                ).sum()
            ),

        })

    components.sort(
        key=lambda item: item["area"],
        reverse=True
    )

    return components


# ============================================================
# VISUALIZATION
# ============================================================

def save_visualization(
    image,
    target,
    probability,
    prediction,
    metadata,
    metrics
):

    fp = prediction & ~target
    fn = ~prediction & target

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(18, 11)
    )

    source = metadata.get(
        "source",
        "unknown"
    )

    patch_name = metadata.get(
        "patch",
        "unknown"
    )

    fig.suptitle(
        f"{source} | {patch_name} | "
        f"FP={metrics['fp']} | FN={metrics['fn']}",
        fontsize=14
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

    # Probability map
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
        f"Prediction: threshold={PREDICTION_THRESHOLD}"
    )

    # Error map
    error_map = np.zeros(
        (*target.shape, 3),
        dtype=np.uint8
    )

    tp = prediction & target

    error_map[tp] = [0, 220, 0]
    error_map[fp] = [255, 0, 0]
    error_map[fn] = [0, 100, 255]

    axes[1, 1].imshow(error_map)

    axes[1, 1].set_title(
        "TP green / FP red / FN blue"
    )

    # FP overlay
    axes[1, 2].imshow(image)

    axes[1, 2].imshow(
        np.ma.masked_where(
            ~fp,
            fp
        ),
        cmap="Reds",
        alpha=0.65
    )

    axes[1, 2].set_title(
        "False positives"
    )

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()

    safe_name = (
        f"{source}_{Path(str(patch_name)).stem}_audit.png"
    )

    output_path = VISUAL_DIR / safe_name

    plt.savefig(
        output_path,
        dpi=130,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# CSV SAVING
# ============================================================

def save_csv(path, rows, fieldnames=None):

    if fieldnames is None:

        if not rows:
            print(f"Нет данных для: {path.name}")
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

    print(f"Сохранено: {path}")


# ============================================================
# SOURCE SUMMARY
# ============================================================

def calculate_source_summary(patch_rows):

    sources = {}

    for row in patch_rows:

        source = row["source"]

        if source not in sources:

            sources[source] = {
                "patches": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "high_confidence_fp_pixels": 0,
            }

        item = sources[source]

        item["patches"] += 1
        item["tp"] += row["tp"]
        item["fp"] += row["fp"]
        item["fn"] += row["fn"]

        item["high_confidence_fp_pixels"] += (
            row["high_confidence_fp_pixels"]
        )

    result = []

    for source, values in sources.items():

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

        result.append({

            "source": source,
            "patches": values["patches"],

            "tp": tp,
            "fp": fp,
            "fn": fn,

            "global_dice": dice,
            "global_precision": precision,
            "global_recall": recall,

            "high_confidence_fp_pixels":
                values["high_confidence_fp_pixels"],

        })

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("RESNET34 TRAIN ERROR AUDIT")
    print("=" * 60)

    model = load_model()

    # Загружаем train без аугментаций
    dataset = CorrosionDatasetV8(
        split="train",
        augment=False
    )

    print(
        f"Количество train-патчей: {len(dataset)}"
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

    patch_rows = []
    component_rows = []

    # Heap хранит только TOP_VISUALIZATIONS
    # самых проблемных патчей.
    visual_candidates = []

    visual_counter = 0

    total_tp = 0
    total_fp = 0
    total_fn = 0

    total_high_confidence_fp = 0

    sample_index = 0

    # ========================================================
    # INFERENCE
    # ========================================================

    with torch.inference_mode():

        for batch_index, batch in enumerate(loader):

            images, masks = batch

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            masks = masks.to(
                DEVICE,
                non_blocking=True
            )

            # ImageNet normalization
            images_normalized = (
                images - mean
            ) / std

            logits = model(
                images_normalized
            )

            probabilities = torch.sigmoid(
                logits
            )

            probabilities = (
                probabilities.cpu().numpy()
            )

            masks = masks.cpu().numpy()
            images = images.cpu().numpy()

            # =================================================
            # PROCESS EACH PATCH
            # =================================================

            for batch_item in range(len(images)):

                metadata = dataset.samples[
                    sample_index
                ]

                image = np.transpose(
                    images[batch_item],
                    (1, 2, 0)
                )

                target = (
                    masks[batch_item, 0] > 0.5
                )

                probability = probabilities[
                    batch_item,
                    0
                ]

                prediction = (
                    probability >= PREDICTION_THRESHOLD
                )

                metrics = calculate_metrics(
                    prediction,
                    target
                )

                fp_mask = (
                    prediction & ~target
                )

                high_confidence_fp = (
                    fp_mask
                    & (
                        probability
                        >= HIGH_CONFIDENCE_THRESHOLD
                    )
                )

                components = find_fp_components(
                    fp_mask,
                    probability
                )

                high_confidence_fp_pixels = int(
                    high_confidence_fp.sum()
                )

                total_tp += metrics["tp"]
                total_fp += metrics["fp"]
                total_fn += metrics["fn"]

                total_high_confidence_fp += (
                    high_confidence_fp_pixels
                )

                source = metadata.get(
                    "source",
                    "unknown"
                )

                patch_name = metadata.get(
                    "patch",
                    str(sample_index)
                )

                # =============================================
                # PATCH METRICS
                # =============================================

                patch_row = {

                    "patch": patch_name,

                    "source": source,

                    "original_image": metadata.get(
                        "original_image",
                        ""
                    ),

                    "x": metadata.get("x", ""),
                    "y": metadata.get("y", ""),

                    "gt_corrosion_percent": float(
                        target.mean() * 100
                    ),

                    "pred_corrosion_percent": float(
                        prediction.mean() * 100
                    ),

                    "tp": metrics["tp"],
                    "fp": metrics["fp"],
                    "fn": metrics["fn"],

                    "dice": metrics["dice"],
                    "iou": metrics["iou"],

                    "precision": metrics["precision"],
                    "recall": metrics["recall"],

                    "high_confidence_fp_pixels":
                        high_confidence_fp_pixels,

                    "fp_components": len(components),

                    "largest_fp_component": (
                        components[0]["area"]
                        if components else 0
                    ),

                }

                patch_rows.append(
                    patch_row
                )

                # =============================================
                # COMPONENT METRICS
                # =============================================

                for component_number, component in enumerate(
                    components,
                    start=1
                ):

                    component_rows.append({

                        "patch": patch_name,

                        "source": source,

                        "original_image": metadata.get(
                            "original_image",
                            ""
                        ),

                        "component_id": component_number,

                        **component,

                    })

                # =============================================
                # TOP VISUALIZATION HEAP
                # =============================================

                if metrics["fp"] > 0:

                    candidate = {

                        "fp": metrics["fp"],

                        "image": image.copy(),

                        "target": target.copy(),

                        "probability": probability.copy(),

                        "prediction": prediction.copy(),

                        "metadata": dict(metadata),

                        "metrics": metrics,

                    }

                    entry = (
                        metrics["fp"],
                        visual_counter,
                        candidate
                    )

                    visual_counter += 1

                    if len(visual_candidates) < TOP_VISUALIZATIONS:

                        heapq.heappush(
                            visual_candidates,
                            entry
                        )

                    elif metrics["fp"] > visual_candidates[0][0]:

                        heapq.heapreplace(
                            visual_candidates,
                            entry
                        )

                sample_index += 1

            # =============================================
            # FREE TEMPORARY MEMORY
            # =============================================

            del images_normalized
            del logits
            del probabilities
            del images
            del masks

            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

            if batch_index % 50 == 0:
                gc.collect()

            print(
                f"\rОбработано: {sample_index}/{len(dataset)}",
                end=""
            )

    print("\nАудит завершён.")

    # ========================================================
    # GLOBAL SUMMARY
    # ========================================================

    total_pixels = (
        len(dataset) * 512 * 512
    )

    global_dice = (
        2 * total_tp
        / (2 * total_tp + total_fp + total_fn + 1e-8)
    )

    global_iou = (
        total_tp
        / (total_tp + total_fp + total_fn + 1e-8)
    )

    global_precision = (
        total_tp
        / (total_tp + total_fp + 1e-8)
    )

    global_recall = (
        total_tp
        / (total_tp + total_fn + 1e-8)
    )

    summary = {

        "train_patches": len(dataset),

        "total_pixels": total_pixels,

        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,

        "global_dice": global_dice,
        "global_iou": global_iou,

        "global_precision": global_precision,
        "global_recall": global_recall,

        "high_confidence_fp_pixels":
            total_high_confidence_fp,

        "prediction_threshold":
            PREDICTION_THRESHOLD,

        "high_confidence_threshold":
            HIGH_CONFIDENCE_THRESHOLD,

        "min_component_area":
            MIN_COMPONENT_AREA,

        "fp_components":
            len(component_rows),

    }

    # ========================================================
    # SAVE CSV BEFORE VISUALIZATIONS
    # ========================================================

    save_csv(
        OUTPUT_DIR / "patch_metrics.csv",
        patch_rows
    )

    save_csv(
        OUTPUT_DIR / "fp_components.csv",
        component_rows,
        fieldnames=[
            "patch",
            "source",
            "original_image",
            "component_id",
            "area",
            "x_min",
            "y_min",
            "x_max",
            "y_max",
            "mean_probability",
            "max_probability",
            "high_confidence_pixels",
        ]
    )

    save_csv(
        OUTPUT_DIR / "summary.csv",
        [summary]
    )

    source_summary = calculate_source_summary(
        patch_rows
    )

    save_csv(
        OUTPUT_DIR / "source_summary.csv",
        source_summary
    )

    # ========================================================
    # SAVE TOP VISUALIZATIONS
    # ========================================================

    print(
        f"\nСохранение визуализаций: "
        f"{len(visual_candidates)}"
    )

    selected = sorted(
        visual_candidates,
        key=lambda entry: entry[0],
        reverse=True
    )

    selected = [
        entry[2]
        for entry in selected
    ]

    for index, item in enumerate(selected, start=1):

        save_visualization(
            item["image"],
            item["target"],
            item["probability"],
            item["prediction"],
            item["metadata"],
            item["metrics"]
        )

        if index % 10 == 0:
            print(
                f"Сохранено визуализаций: "
                f"{index}/{len(selected)}"
            )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 60)
    print("AUDIT SUMMARY")
    print("=" * 60)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nСтатистика по источникам:")

    for row in source_summary:

        print(
            f"\n{row['source']}: "
            f"patches={row['patches']}, "
            f"Dice={row['global_dice']:.4f}, "
            f"Precision={row['global_precision']:.4f}, "
            f"Recall={row['global_recall']:.4f}, "
            f"FP={row['fp']}"
        )

    print("\nВсе результаты сохранены:")
    print(OUTPUT_DIR)

    print("\nАудит успешно завершён.")


if __name__ == "__main__":
    main()
