"""
Аудит разметки Virginia Tech.

Проверяет:
  * наличие маски и JSON;
  * совпадение размеров изображения и маски;
  * долю пикселей коррозии;
  * распределение классов 1/2/3;
  * совпадение растрированных полигонов с PNG-маской (IoU);
  * подозрительные случаи: пустая маска, почти пустая, почти
    полностью залитая, расхождение полигонов и маски.

Результат:
    outputs/virginia_audit/audit.csv
    outputs/virginia_audit/summary.json
    outputs/virginia_audit/suspicious.txt
    outputs/virginia_audit/contact_sheet.jpg

Пример:
    python -m src.datasets.audit_virginia --split all
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.config import OUTPUT_DIR, RAW_VIRGINIA


def rasterize_json(
    json_path: Path,
    size: tuple[int, int],
) -> tuple[np.ndarray, int, Counter]:
    """Растрирует полигоны коррозии в маску размера size (W, H)."""

    with open(json_path, encoding="utf-8") as file:
        data = json.load(file)

    canvas = Image.new("L", size, 0)
    draw = ImageDraw.Draw(canvas)

    labels = Counter()
    polygon_count = 0

    for shape in data.get("shapes", []):
        label = shape.get("label", "")

        if "background" in label.lower():
            continue

        labels[label] += 1

        points = shape.get("points", [])

        if len(points) < 3:
            continue

        draw.polygon(
            [tuple(point) for point in points],
            fill=1,
        )
        polygon_count += 1

    return np.asarray(canvas, dtype=np.uint8) > 0, polygon_count, labels


def load_mask_values(path: Path) -> np.ndarray:
    """
    Читает маску, сохраняя индексы палитры.

    Маски Virginia — PNG в режиме P. Если сделать convert("L"),
    PIL подставит grayscale-цвета палитры (0, 38, ...), и классы
    будут определены неверно.
    """

    with Image.open(path) as source:
        if source.mode == "P":
            return np.asarray(source, dtype=np.uint8)

        return np.asarray(
            source.convert("L"),
            dtype=np.uint8,
        )


def mask_overlay(
    image: Image.Image,
    mask: np.ndarray,
) -> Image.Image:
    base = image.convert("RGB").copy()
    array = np.asarray(base, dtype=np.uint8).copy()

    corrosion = mask > 0

    array[corrosion] = (
        array[corrosion].astype(np.float32) * 0.45
        + np.array([255, 40, 40], dtype=np.float32) * 0.55
    ).astype(np.uint8)

    return Image.fromarray(array)


def audit_image(
    image_path: Path,
    mask_dir: Path,
    json_dir: Path,
) -> dict:
    stem = image_path.stem

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    width, height = image.size

    mask_path = mask_dir / f"{stem}.png"
    json_path = json_dir / f"{stem}.json"

    flags = []

    row = {
        "split": image_path.parent.parent.name,
        "image": image_path.name,
        "stem": stem,
        "width": width,
        "height": height,
        "mask_width": "",
        "mask_height": "",
        "coverage_percent": "",
        "class1_percent": "",
        "class2_percent": "",
        "class3_percent": "",
        "json_shapes": "",
        "raster_iou": "",
        "mask_values": "",
        "flags": "",
    }

    mask = None

    if not mask_path.exists():
        flags.append("missing_mask")
    else:
        mask = load_mask_values(mask_path)

        row["mask_width"] = mask.shape[1]
        row["mask_height"] = mask.shape[0]

        values = sorted(np.unique(mask).tolist())
        row["mask_values"] = "|".join(map(str, values))

        unexpected = set(values) - {0, 1, 2, 3}

        if unexpected:
            flags.append("unexpected_values")

        if mask.shape != (height, width):
            flags.append("size_mismatch")

        total = mask.size

        row["coverage_percent"] = round(
            float(np.count_nonzero(mask) / total * 100.0),
            3,
        )
        row["class1_percent"] = round(
            float(np.count_nonzero(mask == 1) / total * 100.0),
            3,
        )
        row["class2_percent"] = round(
            float(np.count_nonzero(mask == 2) / total * 100.0),
            3,
        )
        row["class3_percent"] = round(
            float(np.count_nonzero(mask == 3) / total * 100.0),
            3,
        )

        coverage = float(row["coverage_percent"])

        if coverage == 0:
            flags.append("empty_mask")
        elif coverage < 1.0:
            flags.append("low_coverage")
        elif coverage > 90.0:
            flags.append("high_coverage")

    if not json_path.exists():
        flags.append("missing_json")
    else:
        try:
            raster, polygon_count, labels = rasterize_json(
                json_path,
                size=(width, height),
            )

            row["json_shapes"] = polygon_count

            if polygon_count == 0:
                flags.append("no_shapes")

            if mask is not None and mask.shape == raster.shape:
                truth = mask > 0
                union = np.count_nonzero(truth | raster)

                if union == 0:
                    iou = 1.0
                else:
                    iou = (
                        np.count_nonzero(truth & raster)
                        / union
                    )

                row["raster_iou"] = round(float(iou), 4)

                if union > 0 and iou < 0.95:
                    flags.append("raster_mismatch")

        except Exception as error:  # noqa: BLE001
            flags.append(f"json_error:{type(error).__name__}")

    row["flags"] = "|".join(flags)

    return row


def build_contact_sheet(
    rows: list[dict],
    output_path: Path,
    count: int,
    thumb_size: int = 360,
) -> None:
    if count <= 0:
        return

    def sort_key(row: dict):
        flags = row["flags"]
        priority = 0 if flags else 1

        iou = row["raster_iou"]
        iou_value = 1.0 if iou == "" else float(iou)

        return (priority, iou_value, row["image"])

    selected = sorted(rows, key=sort_key)[:count]

    columns = 4
    rows_count = int(np.ceil(len(selected) / columns))

    caption_height = 42
    cell_height = thumb_size + caption_height

    sheet = Image.new(
        "RGB",
        (columns * thumb_size, rows_count * cell_height),
        (30, 30, 30),
    )

    draw = ImageDraw.Draw(sheet)

    for index, row in enumerate(selected):
        column = index % columns
        row_index = index // columns

        x = column * thumb_size
        y = row_index * cell_height

        image_path = (
            RAW_VIRGINIA
            / "original"
            / row["split"]
            / "images"
            / row["image"]
        )

        mask_path = (
            RAW_VIRGINIA
            / "original"
            / row["split"]
            / "masks"
            / f"{row['stem']}.png"
        )

        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")

            if mask_path.exists():
                mask = load_mask_values(mask_path)

                if mask.shape[:2] == (image.size[1], image.size[0]):
                    image = mask_overlay(image, mask)

            image.thumbnail((thumb_size, thumb_size))

            sheet.paste(image, (x, y))

        except Exception:  # noqa: BLE001
            draw.rectangle(
                [x, y, x + thumb_size, y + thumb_size],
                fill=(80, 0, 0),
            )

        caption = (
            f"{row['stem']} | {row['flags'] or 'ok'} | "
            f"IoU={row['raster_iou']}"
        )

        draw.text(
            (x + 4, y + thumb_size + 4),
            caption[:60],
            fill=(255, 255, 255),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=90)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Аудит разметки Virginia Tech",
    )

    parser.add_argument(
        "--split",
        choices=["all", "Train", "Test"],
        default="all",
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_DIR / "virginia_audit"),
    )
    parser.add_argument(
        "--contact-sheet",
        type=int,
        default=24,
        help="Сколько проблемных изображений показать (0 — не сохранять)",
    )

    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    splits = (
        ["Train", "Test"]
        if args.split == "all"
        else [args.split]
    )

    rows = []

    for split in splits:
        base = RAW_VIRGINIA / "original" / split

        images_dir = base / "images"
        mask_dir = base / "masks"
        json_dir = base / "json"

        image_paths = sorted(
            images_dir.glob("*.jpeg"),
            key=lambda path: int(path.stem),
        )

        print(f"{split}: {len(image_paths)} изображений")

        for image_path in image_paths:
            rows.append(
                audit_image(image_path, mask_dir, json_dir)
            )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "audit.csv"

    with open(
        csv_path,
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

    flagged = [row for row in rows if row["flags"]]

    suspicious_path = output_dir / "suspicious.txt"

    with open(
        suspicious_path,
        "w",
        encoding="utf-8",
    ) as file:
        for row in sorted(
            flagged,
            key=lambda item: item["image"],
        ):
            file.write(
                f"{row['split']}/{row['stem']}: "
                f"{row['flags']}\n"
            )

    flag_counts = Counter()

    for row in flagged:
        for flag in row["flags"].split("|"):
            flag_counts[flag] += 1

    summary = {
        "images": len(rows),
        "flagged": len(flagged),
        "flag_counts": dict(flag_counts),
        "mean_coverage_percent": round(
            float(np.mean([
                float(row["coverage_percent"])
                for row in rows
                if row["coverage_percent"] != ""
            ])),
            3,
        ),
        "mean_raster_iou": round(
            float(np.mean([
                float(row["raster_iou"])
                for row in rows
                if row["raster_iou"] != ""
            ])),
            4,
        ),
        "worst": [
            {
                "image": f"{row['split']}/{row['stem']}",
                "flags": row["flags"],
                "raster_iou": row["raster_iou"],
                "coverage_percent": row["coverage_percent"],
            }
            for row in sorted(
                flagged,
                key=lambda item: (
                    float(item["raster_iou"])
                    if item["raster_iou"] != ""
                    else 0.0
                ),
            )[:20]
        ],
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    if args.contact_sheet > 0:
        build_contact_sheet(
            rows,
            output_dir / "contact_sheet.jpg",
            count=args.contact_sheet,
        )

    print("\n" + "=" * 60)
    print("АУДИТ VIRGINIA")
    print("=" * 60)
    print("Изображений:  ", summary["images"])
    print("С флагами:    ", summary["flagged"])
    print("Среднее покрытие:", summary["mean_coverage_percent"], "%")
    print("Средний IoU полигонов и маски:", summary["mean_raster_iou"])
    print("Флаги:", dict(flag_counts))

    if summary["worst"]:
        print("\nХудшие случаи:")

        for item in summary["worst"][:10]:
            print(
                f"  {item['image']}: {item['flags']} "
                f"(IoU={item['raster_iou']}, "
                f"coverage={item['coverage_percent']}%)"
            )

    print("\nСохранено:")
    print("  ", csv_path)
    print("  ", suspicious_path)
    print("  ", output_dir / "summary.json")

    if args.contact_sheet > 0:
        print("  ", output_dir / "contact_sheet.jpg")


if __name__ == "__main__":
    main()
