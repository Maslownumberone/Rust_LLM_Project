
from pathlib import Path
from math import ceil
import csv

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "reports"

SPLITS = ["train", "validation", "test"]

CORROSION_COLOR = np.array([61, 245, 61])

# Размеры миниатюр
IMAGE_SIZE = 170
LABEL_HEIGHT = 35

# Количество изображений в одном ряду
COLUMNS = 5

# Цвет фона контактного листа
BACKGROUND = (35, 35, 35)


def create_overlay(image, mask):
    """Накладывает зелёную маску коррозии на фотографию."""

    image_array = np.array(image.convert("RGB"))
    mask_array = np.array(mask.convert("RGB"))

    corrosion_mask = np.all(
        mask_array == CORROSION_COLOR,
        axis=2
    )

    overlay = image_array.copy()

    overlay[corrosion_mask] = (
        0.5 * image_array[corrosion_mask]
        + 0.5 * CORROSION_COLOR
    ).astype(np.uint8)

    percentage = corrosion_mask.mean() * 100

    return Image.fromarray(overlay), percentage


def create_contact_sheet(split):
    images_dir = DATASET_ROOT / split / "images"
    masks_dir = DATASET_ROOT / split / "masks"

    image_files = sorted(images_dir.glob("*.jpg"))

    valid_pairs = []
    report_rows = []

    print(f"\nОбработка раздела: {split}")

    for image_path in image_files:
        mask_path = masks_dir / f"{image_path.stem}.png"

        if not mask_path.exists():
            print(f"Нет маски: {image_path.name}")
            continue

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        with Image.open(mask_path) as source:
            mask = source.convert("RGB")

        if image.size != mask.size:
            print(f"Несовпадение размеров: {image_path.name}")
            continue

        overlay, percentage = create_overlay(image, mask)

        # Уменьшаем изображения для контактного листа
        image.thumbnail((IMAGE_SIZE, IMAGE_SIZE))
        overlay.thumbnail((IMAGE_SIZE, IMAGE_SIZE))

        valid_pairs.append(
            (image_path.stem, image.copy(), overlay.copy(), percentage)
        )

        report_rows.append({
            "split": split,
            "image": image_path.name,
            "corrosion_percent": round(percentage, 4)
        })

    if not valid_pairs:
        print("Нет подходящих пар изображений.")
        return report_rows

    # Размер одной карточки: две миниатюры рядом
    tile_width = IMAGE_SIZE * 2 + 20
    tile_height = IMAGE_SIZE + LABEL_HEIGHT

    rows = ceil(len(valid_pairs) / COLUMNS)

    sheet = Image.new(
        "RGB",
        (
            COLUMNS * tile_width,
            rows * tile_height
        ),
        BACKGROUND
    )

    draw = ImageDraw.Draw(sheet)

    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()

    for index, (name, image, overlay, percentage) in enumerate(valid_pairs):
        row = index // COLUMNS
        column = index % COLUMNS

        x = column * tile_width
        y = row * tile_height

        draw.text(
            (x + 5, y + 5),
            f"{split}/{name} | {percentage:.2f}%",
            fill=(255, 255, 255),
            font=font
        )

        image_y = y + LABEL_HEIGHT

        sheet.paste(image, (x, image_y))
        sheet.paste(
            overlay,
            (x + IMAGE_SIZE + 10, image_y)
        )

    output_path = OUTPUT_DIR / f"{split}_contact_sheet.jpg"

    sheet.save(output_path, quality=95)

    print(f"Проверено пар: {len(valid_pairs)}")
    print(f"Контактный лист сохранён: {output_path}")

    return report_rows


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    for split in SPLITS:
        rows = create_contact_sheet(split)
        all_rows.extend(rows)

    csv_path = OUTPUT_DIR / "dataset_visual_audit.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split",
                "image",
                "corrosion_percent"
            ]
        )

        writer.writeheader()
        writer.writerows(all_rows)

    print("\nАУДИТ ЗАВЕРШЁН")
    print(f"Всего проверено пар: {len(all_rows)}")
    print(f"Отчёт: {csv_path}")


if __name__ == "__main__":
    main()
