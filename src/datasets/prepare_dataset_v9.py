"""
Подготовка датасета v9: патчи 512x512 с поддержкой ignore-масок.

Отличия от v8:
  * можно не считать фон Virginia отрицательным примером
    (--virginia-mode ignore): полигоны размечают коррозию, а не всю
    фотографию, поэтому нули вокруг полигонов — не «чистый металл»;
  * маска 255 означает «не участвует в loss»;
  * manifest содержит valid_percent и ignored_percent;
  * нет глобального состояния — скрипт можно запускать повторно.

Примеры:

    # Бинарный вариант (как v8, но с чистым manifest)
    python -m src.datasets.prepare_dataset_v9

    # Virginia: фон игнорируется, Ostrava остаётся полностью валидной
    python -m src.datasets.prepare_dataset_v9 --virginia-mode ignore

    # Свой список проблемных изображений Virginia (по одному stem)
    python -m src.datasets.prepare_dataset_v9 ^
        --virginia-mode ignore --exclude-virginia excluded.txt
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import (
    PROCESSED_V9,
    PROCESSED_V9_IGNORE,
    RAW_OSTRAVA,
    RAW_VIRGINIA,
)

PATCH_SIZE = 512
IGNORE_INDEX = 255

# 73, 74, 75 — чистые негативы Ostrava: на фото только дерево и
# бетон, коррозии 0 %. Раньше их исключали, и модель так и не
# увидела, что текстура дерева — это не ржавчина. На test именно
# такие кадры (07–10) давали ложные срабатывания. Теперь они
# остаются в обучении как hard negatives.
EXCLUDED_OSTRAVA_TRAIN: set[str] = set()

# У этих 8 изображений маска 5184x3456, а само фото было
# отмасштабировано/обрезано. Простой resize маски не совмещает её с
# полигонами (IoU 0.15-0.32), поэтому пары исключены из обучения.
EXCLUDED_VIRGINIA_TRAIN = {
    "233",
    "234",
    "235",
    "238",
    "240",
    "241",
    "242",
    "243",
}


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        return np.asarray(source.convert("RGB"), dtype=np.uint8)


def load_ostrava_mask(path: Path) -> np.ndarray:
    with Image.open(path) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)

    corrosion = np.all(
        rgb == np.array([61, 245, 61], dtype=np.uint8),
        axis=2,
    )

    if not corrosion.any():
        with Image.open(path) as source:
            grayscale = np.asarray(
                source.convert("L"),
                dtype=np.uint8,
            )

        corrosion = grayscale > 0

    return corrosion.astype(np.uint8)


def load_virginia_mask(
    path: Path,
    mode: str,
) -> np.ndarray:
    with Image.open(path) as source:
        # Маски Virginia — палитровые PNG (mode P).
        # convert("L") подставил бы цвета палитры вместо индексов.
        if source.mode == "P":
            mask = np.asarray(source, dtype=np.uint8)
        else:
            mask = np.asarray(
                source.convert("L"),
                dtype=np.uint8,
            )

    unexpected = set(np.unique(mask).tolist()) - {0, 1, 2, 3}

    if unexpected:
        raise ValueError(
            f"Неизвестные значения маски {path}: {sorted(unexpected)}"
        )

    binary = (mask > 0).astype(np.uint8)

    if mode == "ignore":
        result = np.full_like(binary, IGNORE_INDEX)
        result[binary > 0] = 1
        return result

    return binary


def extract_patch(
    array: np.ndarray,
    y: int,
    x: int,
    patch_size: int,
    is_mask: bool,
    mask_pad_value: int = 0,
) -> np.ndarray:
    height, width = array.shape[:2]

    patch = array[
        y:min(y + patch_size, height),
        x:min(x + patch_size, width),
    ]

    pad_bottom = patch_size - patch.shape[0]
    pad_right = patch_size - patch.shape[1]

    if pad_bottom == 0 and pad_right == 0:
        return patch

    if is_mask:
        pad_widths = [(0, pad_bottom), (0, pad_right)]
        return np.pad(
            patch,
            pad_widths,
            mode="constant",
            constant_values=mask_pad_value,
        )

    pad_widths = [(0, pad_bottom), (0, pad_right), (0, 0)]
    return np.pad(patch, pad_widths, mode="edge")


def read_exclusions(path: Path | None) -> set[str]:
    if path is None:
        return set()

    stems = set()

    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            stems.add(Path(line).stem)

    return stems


def save_patches(
    image: np.ndarray,
    mask: np.ndarray,
    source: str,
    split: str,
    image_name: str,
    output_root: Path,
    patch_size: int,
    manifest_rows: list[dict],
    overwrite: bool,
    mask_pad_value: int = 0,
    skip_fully_ignored: bool = False,
) -> int:
    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Размеры изображения и маски не совпадают: "
            f"{image_name}: {image.shape[:2]} vs {mask.shape}"
        )

    height, width = mask.shape

    images_dir = output_root / split / "images"
    masks_dir = output_root / split / "masks"

    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    positions_y = range(0, height, patch_size)
    positions_x = range(0, width, patch_size)

    patch_number = 0
    saved = 0
    skipped = 0
    skipped_empty = 0

    for y in positions_y:
        for x in positions_x:
            patch_number += 1

            patch_name = (
                f"{source}_{image_name}_{patch_number:03d}.png"
            )

            image_path = images_dir / patch_name
            mask_path = masks_dir / patch_name

            mask_patch = extract_patch(
                mask,
                y,
                x,
                patch_size,
                is_mask=True,
                mask_pad_value=mask_pad_value,
            )

            corrosion_percent = float(
                np.count_nonzero(mask_patch == 1)
                / mask_patch.size
                * 100.0
            )

            valid_percent = float(
                np.count_nonzero(mask_patch != IGNORE_INDEX)
                / mask_patch.size
                * 100.0
            )

            # В ignore-режиме патч без единого размеченного пикселя
            # не даёт ни одного обучающего сигнала. Не тратим на него
            # место и эпохи.
            if skip_fully_ignored and valid_percent == 0.0:
                skipped_empty += 1
                continue

            image_patch = extract_patch(
                image,
                y,
                x,
                patch_size,
                is_mask=False,
            )

            if (
                not overwrite
                and image_path.exists()
                and mask_path.exists()
            ):
                skipped += 1
            else:
                Image.fromarray(image_patch).save(
                    image_path,
                    format="PNG",
                    compress_level=1,
                )

                Image.fromarray(mask_patch, mode="L").save(
                    mask_path,
                    format="PNG",
                    compress_level=1,
                )

                saved += 1

            manifest_rows.append({
                "patch": patch_name,
                "source": source,
                "original_image": image_name,
                "split": split,
                "x": x,
                "y": y,
                "original_width": width,
                "original_height": height,
                "corrosion_percent": round(corrosion_percent, 4),
                "valid_percent": round(valid_percent, 4),
                "ignored_percent": round(100.0 - valid_percent, 4),
            })

    empty_note = (
        f", без разметки {skipped_empty}"
        if skipped_empty
        else ""
    )

    print(
        f"  {source}/{image_name}: {patch_number} патчей, "
        f"создано {saved}, пропущено {skipped}{empty_note}"
    )

    return patch_number


def process_ostrava(
    output_root: Path,
    patch_size: int,
    manifest_rows: list[dict],
    overwrite: bool,
) -> None:
    for source_split, output_split in [
        ("train", "train"),
        ("validation", "validation"),
        ("test", "test_ostrava"),
    ]:
        images_dir = RAW_OSTRAVA / source_split / "images"
        masks_dir = RAW_OSTRAVA / source_split / "masks"

        image_paths = sorted(images_dir.glob("*.jpg"))

        print(
            f"\nOSTRAVA {source_split}: {len(image_paths)} изображений"
        )

        for image_path in image_paths:
            if (
                source_split == "train"
                and image_path.stem in EXCLUDED_OSTRAVA_TRAIN
            ):
                print(f"  [SKIP] {image_path.name}")
                continue

            mask_path = masks_dir / f"{image_path.stem}.png"

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

            image = load_image(image_path)
            mask = load_ostrava_mask(mask_path)

            save_patches(
                image=image,
                mask=mask,
                source="ostrava",
                split=output_split,
                image_name=image_path.stem,
                output_root=output_root,
                patch_size=patch_size,
                manifest_rows=manifest_rows,
                overwrite=overwrite,
            )


def process_virginia(
    output_root: Path,
    patch_size: int,
    virginia_mode: str,
    exclusions: set[str],
    manifest_rows: list[dict],
    overwrite: bool,
) -> None:
    for source_split, output_split in [
        ("Train", "train"),
        ("Test", "test_virginia"),
    ]:
        base = RAW_VIRGINIA / "original" / source_split

        images_dir = base / "images"
        masks_dir = base / "masks"

        image_paths = sorted(
            images_dir.glob("*.jpeg"),
            key=lambda path: int(path.stem),
        )

        print(
            f"\nVIRGINIA {source_split}: {len(image_paths)} изображений"
        )

        skipped_pairs = 0

        for image_path in image_paths:
            if (
                source_split == "Train"
                and image_path.stem
                in EXCLUDED_VIRGINIA_TRAIN | exclusions
            ):
                print(f"  [SKIP] {image_path.name} (исключено)")
                skipped_pairs += 1
                continue

            mask_path = masks_dir / f"{image_path.stem}.png"

            if not mask_path.exists():
                print(
                    f"  [SKIP] {image_path.name}: нет маски"
                )
                skipped_pairs += 1
                continue

            image = load_image(image_path)
            mask = load_virginia_mask(mask_path, virginia_mode)

            if image.shape[:2] != mask.shape:
                print(
                    f"  [SKIP] {image_path.name}: "
                    f"изображение {image.shape[:2]}, "
                    f"маска {mask.shape}"
                )
                skipped_pairs += 1
                continue

            save_patches(
                image=image,
                mask=mask,
                source="virginia",
                split=output_split,
                image_name=image_path.stem,
                output_root=output_root,
                patch_size=patch_size,
                manifest_rows=manifest_rows,
                overwrite=overwrite,
                mask_pad_value=(
                    IGNORE_INDEX
                    if virginia_mode == "ignore"
                    else 0
                ),
                skip_fully_ignored=(
                    virginia_mode == "ignore"
                    and output_split == "train"
                ),
            )

        if skipped_pairs:
            print(f"  Пропущено пар: {skipped_pairs}")


def save_manifest(
    output_root: Path,
    rows: list[dict],
) -> None:
    path = output_root / "manifest.csv"

    fieldnames = [
        "patch",
        "source",
        "original_image",
        "split",
        "x",
        "y",
        "original_width",
        "original_height",
        "corrosion_percent",
        "valid_percent",
        "ignored_percent",
    ]

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nManifest: {path} ({len(rows)} строк)")


def print_summary(rows: list[dict]) -> None:
    counts = Counter(
        (row["split"], row["source"]) for row in rows
    )

    print("\n" + "=" * 65)
    print("ИТОГО")
    print("=" * 65)

    for (split, source), count in sorted(counts.items()):
        print(f"{split:15} {source:10} {count:6} патчей")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Подготовка датасета v9",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Корень датасета (по умолчанию зависит от режима)",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=PATCH_SIZE,
    )
    parser.add_argument(
        "--virginia-mode",
        choices=["binary", "ignore"],
        default="binary",
        help=(
            "binary — фон Virginia считается отрицательным; "
            "ignore — фон не участвует в loss"
        ),
    )
    parser.add_argument(
        "--exclude-virginia",
        default=None,
        help="Файл со stem-ами проблемных изображений Virginia",
    )
    parser.add_argument(
        "--sources",
        default="ostrava,virginia",
        help="Какие источники обрабатывать",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Перезаписать уже существующие патчи",
    )

    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    if args.output is not None:
        output_root = Path(args.output)
    elif args.virginia_mode == "ignore":
        output_root = PROCESSED_V9_IGNORE
    else:
        output_root = PROCESSED_V9

    output_root.mkdir(parents=True, exist_ok=True)

    sources = {
        item.strip().lower()
        for item in args.sources.split(",")
        if item.strip()
    }

    exclusions = read_exclusions(
        Path(args.exclude_virginia)
        if args.exclude_virginia
        else None
    )

    manifest_rows: list[dict] = []

    print("=" * 65)
    print("ПОДГОТОВКА DATASET V9")
    print("=" * 65)
    print("Выход:          ", output_root)
    print("Режим Virginia: ", args.virginia_mode)
    print("Патч:           ", args.patch_size)
    print("Источники:      ", sorted(sources))

    if "ostrava" in sources:
        process_ostrava(
            output_root=output_root,
            patch_size=args.patch_size,
            manifest_rows=manifest_rows,
            overwrite=args.overwrite,
        )

    if "virginia" in sources:
        process_virginia(
            output_root=output_root,
            patch_size=args.patch_size,
            virginia_mode=args.virginia_mode,
            exclusions=exclusions,
            manifest_rows=manifest_rows,
            overwrite=args.overwrite,
        )

    save_manifest(output_root, manifest_rows)
    print_summary(manifest_rows)

    print("\nГотово.")


if __name__ == "__main__":
    main()
