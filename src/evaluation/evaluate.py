"""
Единая честная оценка модели на полных изображениях.

Примеры:

    # Калибровка порога на validation (Ostrava)
    python -m src.evaluation.evaluate ^
        --model resnet34 --dataset ostrava --split validation --sweep

    # Финальная оценка на test с зафиксированным порогом
    python -m src.evaluation.evaluate ^
        --model resnet34 --dataset ostrava --split test --threshold 0.55

    # Проверка на Virginia Tech test (домен не совпадает с обучением)
    python -m src.evaluation.evaluate ^
        --model resnet34 --dataset virginia --split test --threshold 0.55

Скрипт считает и macro- (среднее по изображениям), и micro-
(по всем пикселям) метрики, сохраняет per-image CSV, bootstrap-CI
и визуализации. Подбор порога на test запрещён без явного флага.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

from src.config import (
    OUTPUT_DIR,
    PATCH_SIZE,
    RAW_OSTRAVA,
    RAW_VIRGINIA,
    get_model_spec,
)
from src.evaluation.metrics import (
    bootstrap_ci,
    evaluate_image,
    macro_average,
    micro_average,
)
from src.inference.engine import (
    load_image_rgb,
    predict_probability_map,
)
from src.models.registry import load_model

THRESHOLDS = np.round(np.arange(0.30, 0.951, 0.05), 2)


# ============================================================
# ДАННЫЕ
# ============================================================

def list_ostrava(split: str) -> list[dict]:
    split_dir = RAW_OSTRAVA / split

    images_dir = split_dir / "images"
    masks_dir = split_dir / "masks"

    if not images_dir.exists():
        raise FileNotFoundError(images_dir)

    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    samples = []

    for image_path in image_paths:
        mask_path = masks_dir / f"{image_path.stem}.png"

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        samples.append({
            "name": image_path.stem,
            "image_path": image_path,
            "mask_path": mask_path,
            "source": "ostrava",
        })

    return samples


def list_virginia(split: str) -> list[dict]:
    if split == "validation":
        raise ValueError(
            "У Virginia Tech нет validation-сплита. "
            "Используйте --split train или --split test."
        )

    split_dir = RAW_VIRGINIA / "original" / (
        "Train" if split == "train" else "Test"
    )

    images_dir = split_dir / "images"
    masks_dir = split_dir / "masks"

    if not images_dir.exists():
        raise FileNotFoundError(images_dir)

    image_paths = sorted(
        images_dir.glob("*.jpeg"),
        key=lambda path: int(path.stem),
    )

    samples = []

    for image_path in image_paths:
        mask_path = masks_dir / f"{image_path.stem}.png"

        if not mask_path.exists():
            print(f"[SKIP] нет маски: {image_path.name}")
            continue

        samples.append({
            "name": image_path.stem,
            "image_path": image_path,
            "mask_path": mask_path,
            "source": "virginia",
        })

    return samples


def load_mask(path: Path, source: str) -> np.ndarray:
    with Image.open(path) as image:
        if source == "ostrava":
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)

            corrosion = np.all(
                rgb == np.array([61, 245, 61], dtype=np.uint8),
                axis=2,
            )

            if not corrosion.any():
                # На случай старых бинарных масок без зелёного цвета.
                grayscale = np.asarray(
                    image.convert("L"),
                    dtype=np.uint8,
                )
                corrosion = grayscale > 0

            return corrosion.astype(np.uint8)

        # Маски Virginia — палитровые PNG. convert("L") заменил бы
        # индексы классов на grayscale-цвета палитры.
        if image.mode == "P":
            mask = np.asarray(image, dtype=np.uint8)
        else:
            mask = np.asarray(
                image.convert("L"),
                dtype=np.uint8,
            )

        return (mask > 0).astype(np.uint8)


# ============================================================
# ВИЗУАЛИЗАЦИЯ
# ============================================================

def _resize_for_display(
    image: np.ndarray,
    target: np.ndarray,
    probabilities: np.ndarray,
    max_side: int = 1400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))

    if scale >= 1.0:
        return image, target, probabilities

    new_size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )

    image_small = np.asarray(
        Image.fromarray(image).resize(new_size, Image.BILINEAR)
    )

    target_small = np.asarray(
        Image.fromarray((target * 255).astype(np.uint8)).resize(
            new_size,
            Image.NEAREST,
        )
    ) > 127

    probability_small = np.asarray(
        Image.fromarray(
            probabilities.astype(np.float32)
        ).resize(new_size, Image.BILINEAR)
    )

    return image_small, target_small, probability_small


def save_visualization(
    image: np.ndarray,
    target: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    path: Path,
    title: str,
) -> None:
    prediction = probabilities >= threshold

    target_rgb = np.zeros_like(image)
    target_rgb[target] = [0, 255, 0]

    prediction_rgb = np.zeros_like(image)
    prediction_rgb[prediction] = [255, 0, 0]

    errors = image.copy()

    tp = target & prediction
    fp = ~target & prediction
    fn = target & ~prediction

    errors[tp] = (
        errors[tp].astype(np.float32) * 0.45
        + np.array([0, 255, 0], dtype=np.float32) * 0.55
    ).astype(np.uint8)

    errors[fp] = (
        errors[fp].astype(np.float32) * 0.45
        + np.array([255, 0, 0], dtype=np.float32) * 0.55
    ).astype(np.uint8)

    errors[fn] = (
        errors[fn].astype(np.float32) * 0.45
        + np.array([0, 120, 255], dtype=np.float32) * 0.55
    ).astype(np.uint8)

    panels = [
        (image, "Original"),
        (target_rgb, "Ground truth (green)"),
        (prediction_rgb, "Prediction (red)"),
        (errors, "TP green | FP red | FN blue"),
    ]

    height, width = image.shape[:2]
    header = 70

    canvas = Image.new(
        "RGB",
        (width * 2, height * 2 + header),
        (30, 30, 30),
    )

    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), title, fill=(255, 255, 255))
    draw.text(
        (12, 32),
        f"threshold={threshold:.2f}",
        fill=(200, 200, 200),
    )

    positions = [
        (0, header),
        (width, header),
        (0, header + height),
        (width, header + height),
    ]

    for (panel, label), (x, y) in zip(panels, positions):
        canvas.paste(Image.fromarray(panel), (x, y))
        draw.text(
            (x + 8, y + 6),
            label,
            fill=(255, 255, 255),
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


# ============================================================
# СОХРАНЕНИЕ
# ============================================================

def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def summarize(
    rows: list[dict],
    threshold: float,
    model_name: str,
    dataset: str,
    split: str,
    overlap: float,
    checkpoint: str,
    bootstrap: int,
) -> dict:
    macro = macro_average(rows)
    micro = micro_average(rows)

    dice_values = [float(row["dice"]) for row in rows]
    ci_low, ci_high = bootstrap_ci(
        dice_values,
        n_boot=bootstrap,
    )

    return {
        "model": model_name,
        "dataset": dataset,
        "split": split,
        "threshold": float(threshold),
        "n_images": len(rows),
        "macro_dice": macro["dice"],
        "macro_dice_ci_low": ci_low,
        "macro_dice_ci_high": ci_high,
        "macro_iou": macro["iou"],
        "macro_precision": macro["precision"],
        "macro_recall": macro["recall"],
        "micro_dice": micro["dice"],
        "micro_iou": micro["iou"],
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "dice_std": float(np.std(dice_values)),
        "dice_min": float(np.min(dice_values)),
        "dice_max": float(np.max(dice_values)),
        "precision_recall_gap": abs(
            macro["precision"] - macro["recall"]
        ),
        "overlap": float(overlap),
        "checkpoint": checkpoint,
    }


# ============================================================
# MAIN
# ============================================================

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Оценка модели на полных изображениях",
    )

    parser.add_argument("--model", default="resnet34")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--dataset",
        choices=["ostrava", "virginia"],
        default="ostrava",
    )
    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="validation",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument(
        "--allow-test-sweep",
        action="store_true",
        help="Разрешить подбор порога на test (утечка, только для отладки)",
    )
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument(
        "--max-visualizations",
        type=int,
        default=12,
        help="Сколько изображений сохранить (0 — все)",
    )
    parser.add_argument("--no-visualizations", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    if args.sweep and args.split == "test" and not args.allow_test_sweep:
        raise SystemExit(
            "Подбор порога на test — это утечка. "
            "Калибруйте порог на validation, а для test передайте "
            "--threshold. Если это осознанная отладка, добавьте "
            "--allow-test-sweep."
        )

    if args.dataset == "virginia" and args.split == "validation":
        raise SystemExit(
            "У Virginia Tech нет validation. Используйте test."
        )

    spec = get_model_spec(args.model)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA недоступна, переключаюсь на CPU")
        device = "cpu"

    samples = (
        list_ostrava(args.split)
        if args.dataset == "ostrava"
        else list_virginia(args.split)
    )

    if args.max_images > 0:
        samples = samples[:args.max_images]

    if not samples:
        raise SystemExit("Не найдено ни одного изображения")

    if args.sweep:
        thresholds = [
            float(value)
            for value in THRESHOLDS
        ]
    else:
        thresholds = [
            float(
                args.threshold
                if args.threshold is not None
                else spec.threshold
            )
        ]

    run_dir_name = f"{spec.name}_{args.dataset}_{args.split}"

    if not args.sweep:
        run_dir_name += (
            f"_thr{thresholds[0]:.2f}".replace(".", "")
        )

    output_dir = (
        Path(args.output)
        if args.output is not None
        else OUTPUT_DIR / "eval" / run_dir_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("ОЦЕНКА МОДЕЛИ")
    print("=" * 70)
    print("Модель:      ", spec.name)
    print("Архитектура: ", spec.architecture)
    print("Нормализация:", spec.normalize)
    print("Чекпоинт:    ", args.checkpoint or spec.checkpoint)
    print("Датасет:     ", args.dataset, "/", args.split)
    print("Изображений: ", len(samples))
    print("Устройство:  ", device)
    print("Порог(и):    ", thresholds)
    print("Перекрытие:  ", args.overlap)

    if args.dataset == "virginia":
        print(
            "\n[ВАЖНО] Разметка Virginia — полигоны, а не полная "
            "попиксельная маска. Низкий recall здесь может означать "
            "неполную разметку, а не ошибку модели."
        )

    model, metadata = load_model(
        spec,
        device=device,
        checkpoint_path=args.checkpoint,
    )

    if metadata.get("epoch") is not None:
        print(
            "Эпоха чекпоинта:",
            metadata.get("epoch"),
            "| val Dice:",
            metadata.get("val_dice"),
        )

    per_image_rows: list[dict] = []
    skipped: list[dict] = []

    visualize = not args.no_visualizations
    display_cache: list[dict] = []

    max_visualizations = (
        len(samples)
        if args.max_visualizations == 0
        else args.max_visualizations
    )

    for index, sample in enumerate(
        tqdm(samples, desc="Инференс")
    ):
        image = load_image_rgb(sample["image_path"])

        target = load_mask(
            sample["mask_path"],
            sample["source"],
        )

        if image.shape[:2] != target.shape:
            message = (
                f"{sample['name']}: изображение {image.shape[:2]}, "
                f"маска {target.shape}"
            )
            print(f"[SKIP] {message}")
            skipped.append({
                "image": sample["name"],
                "reason": message,
            })
            continue

        probabilities = predict_probability_map(
            model=model,
            image=image,
            spec=spec,
            device=device,
            patch_size=PATCH_SIZE,
            overlap=args.overlap,
            batch_size=args.batch_size,
        )

        for threshold in thresholds:
            metrics = evaluate_image(
                probabilities,
                target,
                threshold=threshold,
            )

            per_image_rows.append({
                "model": spec.name,
                "dataset": args.dataset,
                "split": args.split,
                "threshold": float(threshold),
                "image": sample["name"],
                "width": image.shape[1],
                "height": image.shape[0],
                "gt_percent": float(target.mean() * 100.0),
                "pred_percent": float(
                    (probabilities >= threshold).mean() * 100.0
                ),
                **metrics,
            })

        if visualize and len(display_cache) < max_visualizations:
            small_image, small_target, small_probability = (
                _resize_for_display(image, target, probabilities)
            )

            display_cache.append({
                "name": sample["name"],
                "image": small_image,
                "target": small_target,
                "probabilities": small_probability,
            })

    if not per_image_rows:
        raise SystemExit("Все изображения пропущены — нечего оценивать")

    # Сводка по каждому порогу.
    summary_rows = []

    for threshold in thresholds:
        rows = [
            row
            for row in per_image_rows
            if row["threshold"] == float(threshold)
        ]

        summary_rows.append(
            summarize(
                rows=rows,
                threshold=threshold,
                model_name=spec.name,
                dataset=args.dataset,
                split=args.split,
                overlap=args.overlap,
                checkpoint=str(
                    args.checkpoint or spec.checkpoint
                ),
                bootstrap=args.bootstrap,
            )
        )

    if args.sweep:
        best_row = max(
            summary_rows,
            key=lambda row: (
                row["macro_dice"],
                -row["precision_recall_gap"],
            ),
        )
    else:
        best_row = summary_rows[0]

    chosen_threshold = best_row["threshold"]

    print("\n" + "=" * 70)
    print("РЕЗУЛЬТАТЫ")
    print("=" * 70)

    print(
        f"{'thr':>5} {'macroDice':>10} {'95% CI':>18} "
        f"{'microDice':>10} {'P':>7} {'R':>7}"
    )

    for row in summary_rows:
        print(
            f"{row['threshold']:>5.2f} "
            f"{row['macro_dice']:>10.4f} "
            f"[{row['macro_dice_ci_low']:.3f}, "
            f"{row['macro_dice_ci_high']:.3f}] "
            f"{row['micro_dice']:>10.4f} "
            f"{row['macro_precision']:>7.4f} "
            f"{row['macro_recall']:>7.4f}"
        )

    print(
        f"\nВыбранный порог: {chosen_threshold:.2f} "
        f"(macro Dice {best_row['macro_dice']:.4f})"
    )

    if args.sweep:
        print(
            "Порог выбран по этой же выборке. "
            "Для честной оценки зафиксируйте его и запустите test."
        )

    # Файлы.
    save_csv(
        output_dir / "summary.csv",
        summary_rows,
    )

    if args.sweep:
        save_csv(
            output_dir / "threshold_sweep.csv",
            summary_rows,
        )
        save_csv(
            output_dir / "per_image_all_thresholds.csv",
            per_image_rows,
        )

    chosen_rows = [
        row
        for row in per_image_rows
        if row["threshold"] == chosen_threshold
    ]

    save_csv(
        output_dir / "per_image.csv",
        chosen_rows,
    )

    if skipped:
        save_csv(output_dir / "skipped.csv", skipped)

    # Визуализации.
    if visualize and display_cache:
        visual_dir = output_dir / "visualizations"
        visual_dir.mkdir(parents=True, exist_ok=True)

        metrics_by_name = {
            row["image"]: row
            for row in chosen_rows
        }

        for item in tqdm(display_cache, desc="Визуализации"):
            row = metrics_by_name.get(item["name"], {})

            title = (
                f"{spec.name} | {item['name']} | "
                f"Dice={row.get('dice', float('nan')):.3f} | "
                f"P={row.get('precision', float('nan')):.3f} | "
                f"R={row.get('recall', float('nan')):.3f}"
            )

            save_visualization(
                image=item["image"],
                target=item["target"],
                probabilities=item["probabilities"],
                threshold=chosen_threshold,
                path=visual_dir / f"{item['name']}.png",
                title=title,
            )

    run_info = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model": spec.name,
        "architecture": spec.architecture,
        "normalize": spec.normalize,
        "checkpoint": str(args.checkpoint or spec.checkpoint),
        "dataset": args.dataset,
        "split": args.split,
        "threshold": chosen_threshold,
        "overlap": args.overlap,
        "patch_size": PATCH_SIZE,
        "device": str(device),
        "n_images": len(chosen_rows),
        "n_skipped": len(skipped),
        "sweep": args.sweep,
        "metadata": {
            key: value
            for key, value in metadata.items()
            if isinstance(value, (str, int, float, bool, type(None)))
        },
    }

    with open(
        output_dir / "run.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            run_info,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nСохранено:")
    print("  ", output_dir / "summary.csv")
    print("  ", output_dir / "per_image.csv")

    if visualize and display_cache:
        print("  ", output_dir / "visualizations")

    print("\nГотово.")


if __name__ == "__main__":
    main()
