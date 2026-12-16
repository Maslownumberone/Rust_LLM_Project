"""
Единый инференс: одно фото или папка с фотографиями.

Примеры:

    python -m src.inference.predict photo.jpg
    python -m src.inference.predict photos/ --model unet_v4
    python -m src.inference.predict photo.jpg --model resnet34 ^
        --threshold 0.55 --overlap 0.25

Для каждой фотографии сохраняются маска, цветное наложение, карта
вероятностей и JSON с параметрами запуска.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config import (
    DEFAULT_MODEL,
    MODEL_SPECS,
    OUTPUT_DIR,
    PATCH_SIZE,
    get_checkpoint_path,
    get_model_spec,
)
from src.inference.engine import (
    load_image_rgb,
    predict_probability_map,
)
from src.models.registry import load_model

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def collect_images(path: Path, recursive: bool = False) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(
                f"Неподдерживаемый формат: {path.suffix}"
            )
        return [path]

    if not path.is_dir():
        raise FileNotFoundError(path)

    pattern = "**/*" if recursive else "*"

    return sorted(
        item
        for item in path.glob(pattern)
        if item.is_file()
        and item.suffix.lower() in IMAGE_EXTENSIONS
    )


def _unique_stem(output_dir: Path, stem: str) -> str:
    """Один суффикс для mask/overlay/probability/info при повторном запуске."""

    suffixes = (
        "_mask.png",
        "_overlay.png",
        "_probability.png",
        "_info.json",
    )

    candidate = stem
    index = 1

    while any(
        (output_dir / f"{candidate}{suffix}").exists()
        for suffix in suffixes
    ):
        index += 1
        candidate = f"{stem}_{index}"

    return candidate


def save_prediction(
    image: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    output_dir: Path,
    stem: str,
    metadata: dict,
    save_probability: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    mask = (probabilities >= threshold).astype(np.uint8)
    corrosion_percent = float(mask.mean() * 100.0)

    output_stem = _unique_stem(output_dir, stem)

    mask_path = output_dir / f"{output_stem}_mask.png"
    Image.fromarray(mask * 255).save(mask_path)

    overlay = image.astype(np.float32).copy()

    corrosion = mask.astype(bool)
    overlay[corrosion] = (
        overlay[corrosion] * 0.45
        + np.array([0, 255, 80], dtype=np.float32) * 0.55
    )

    overlay_path = output_dir / f"{output_stem}_overlay.png"
    Image.fromarray(
        np.clip(overlay, 0, 255).astype(np.uint8)
    ).save(overlay_path)

    probability_path = None

    if save_probability:
        probability_path = (
            output_dir / f"{output_stem}_probability.png"
        )
        Image.fromarray(
            (probabilities * 255).astype(np.uint8)
        ).save(probability_path)

    info = {
        "image": metadata["image"],
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "model": metadata["model"],
        "architecture": metadata["architecture"],
        "checkpoint": metadata["checkpoint"],
        "normalize": metadata["normalize"],
        "threshold": float(threshold),
        "overlap": float(metadata["overlap"]),
        "patch_size": int(metadata["patch_size"]),
        "device": metadata["device"],
        "corrosion_percent": corrosion_percent,
        "predicted_pixels": int(mask.sum()),
        "mask": str(mask_path),
        "overlay": str(overlay_path),
        "probability": (
            str(probability_path)
            if probability_path is not None
            else None
        ),
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }

    info_path = output_dir / f"{output_stem}_info.json"

    with open(info_path, "w", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=2)

    return {
        "image": metadata["image"],
        "width": info["width"],
        "height": info["height"],
        "corrosion_percent": corrosion_percent,
        "threshold": float(threshold),
        "model": metadata["model"],
        "mask": str(mask_path),
        "overlay": str(overlay_path),
        "probability": (
            str(probability_path)
            if probability_path is not None
            else ""
        ),
        "info": str(info_path),
    }


def predict_image(
    image_path: str | Path,
    model=None,
    spec=None,
    model_name: str = DEFAULT_MODEL,
    device: str = "auto",
    threshold: float | None = None,
    overlap: float = 0.25,
    batch_size: int = 4,
) -> dict:
    """Программный API: вернуть маску и карту вероятностей."""

    image_path = Path(image_path)

    if model is not None and spec is None:
        raise ValueError(
            "Если передаёте готовую model, передайте и spec: "
            "иначе нельзя гарантировать правильную нормализацию."
        )

    spec = spec or get_model_spec(model_name)

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if model is None:
        model, _ = load_model(spec, device=device)

    image = load_image_rgb(image_path)

    probabilities = predict_probability_map(
        model=model,
        image=image,
        spec=spec,
        device=device,
        patch_size=PATCH_SIZE,
        overlap=overlap,
        batch_size=batch_size,
    )

    chosen_threshold = (
        spec.threshold if threshold is None else threshold
    )

    return {
        "image": image,
        "probabilities": probabilities,
        "mask": (probabilities >= chosen_threshold).astype(np.uint8),
        "threshold": float(chosen_threshold),
        "corrosion_percent": float(
            (probabilities >= chosen_threshold).mean() * 100.0
        ),
    }


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Поиск коррозии на фотографии",
    )

    parser.add_argument(
        "image",
        type=str,
        help="Файл или папка с изображениями",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Имя модели: {', '.join(sorted(MODEL_SPECS))}",
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output",
        default=str(OUTPUT_DIR / "predictions"),
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument(
        "--no-probability",
        action="store_true",
        help="Не сохранять карту вероятностей",
    )

    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    input_path = Path(args.image)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    spec = get_model_spec(args.model)

    checkpoint = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else get_checkpoint_path(spec)
    )

    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    device = args.device

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA недоступна, переключаюсь на CPU")
        device = "cpu"

    threshold = (
        spec.threshold
        if args.threshold is None
        else args.threshold
    )

    images = collect_images(input_path, recursive=args.recursive)

    if not images:
        raise SystemExit("Не найдено ни одного изображения")

    output_dir = Path(args.output)

    print("=" * 65)
    print("ПОИСК КОРРОЗИИ")
    print("=" * 65)
    print("Модель:      ", spec.name)
    print("Архитектура: ", spec.architecture)
    print("Нормализация:", spec.normalize)
    print("Чекпоинт:    ", checkpoint)
    print("Порог:       ", threshold)
    print("Перекрытие:  ", args.overlap)
    print("Устройство:  ", device)
    print("Изображений: ", len(images))
    print("Вывод:       ", output_dir)

    model, metadata = load_model(
        spec,
        device=device,
        checkpoint_path=checkpoint,
    )

    if metadata.get("epoch") is not None:
        print(
            "Эпоха чекпоинта:",
            metadata.get("epoch"),
            "| val Dice:",
            metadata.get("val_dice"),
        )

    rows = []

    for image_path in images:
        image = load_image_rgb(image_path)

        probabilities = predict_probability_map(
            model=model,
            image=image,
            spec=spec,
            device=device,
            patch_size=PATCH_SIZE,
            overlap=args.overlap,
            batch_size=args.batch_size,
        )

        row = save_prediction(
            image=image,
            probabilities=probabilities,
            threshold=threshold,
            output_dir=output_dir,
            stem=image_path.stem,
            metadata={
                "image": str(image_path),
                "model": spec.name,
                "architecture": spec.architecture,
                "checkpoint": str(checkpoint),
                "normalize": spec.normalize,
                "overlap": args.overlap,
                "patch_size": PATCH_SIZE,
                "device": str(device),
            },
            save_probability=not args.no_probability,
        )

        rows.append(row)

        print(
            f"{image_path.name}: "
            f"{row['corrosion_percent']:.2f}% коррозии "
            f"({row['width']}x{row['height']})"
        )

    summary_path = output_dir / "summary.csv"

    with open(
        summary_path,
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

    print("\nГотово. Сводка:", summary_path)


if __name__ == "__main__":
    main()
