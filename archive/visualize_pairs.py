
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "reports"

SPLITS = ["train", "validation", "test"]

SAMPLES_PER_SPLIT = 6
IMAGE_SIZE = 256

random.seed(42)


def create_preview(split):
    images_dir = DATA_ROOT / split / "images"
    masks_dir = DATA_ROOT / split / "masks"

    image_files = sorted(images_dir.glob("*.png"))

    if not image_files:
        print(f"Нет изображений в разделе {split}")
        return

    samples = random.sample(
        image_files,
        min(SAMPLES_PER_SPLIT, len(image_files))
    )

    row_height = IMAGE_SIZE + 35
    canvas = Image.new(
        "RGB",
        (IMAGE_SIZE * 3, row_height * len(samples)),
        (35, 35, 35)
    )

    draw = ImageDraw.Draw(canvas)

    for index, image_path in enumerate(samples):
        mask_path = masks_dir / image_path.name

        if not mask_path.exists():
            print(f"Не найдена маска: {mask_path}")
            continue

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        with Image.open(mask_path) as source:
            mask = source.convert("L")

        if image.size != mask.size:
            print(f"Размеры не совпадают: {image_path.name}")
            continue

        image.thumbnail((IMAGE_SIZE, IMAGE_SIZE))
        mask.thumbnail((IMAGE_SIZE, IMAGE_SIZE))

        image_array = np.array(image).copy()
        mask_array = np.array(mask)

        overlay_array = image_array.copy()

        corrosion_pixels = mask_array > 0

        green = np.array([61, 245, 61])

        overlay_array[corrosion_pixels] = (
            0.5 * image_array[corrosion_pixels]
            + 0.5 * green
        ).astype(np.uint8)

        overlay = Image.fromarray(overlay_array)

        y = index * row_height

        canvas.paste(image, (0, y + 30))
        canvas.paste(mask.convert("RGB"), (IMAGE_SIZE, y + 30))
        canvas.paste(overlay, (IMAGE_SIZE * 2, y + 30))

        draw.text((5, y + 5), f"{image_path.stem} | Фото", fill="white")
        draw.text((IMAGE_SIZE + 5, y + 5), "Маска", fill="white")
        draw.text((IMAGE_SIZE * 2 + 5, y + 5), "Наложение", fill="white")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"patch_preview_{split}.jpg"
    canvas.save(output_path, quality=95)

    print(f"Сохранено: {output_path}")


def main():
    for split in SPLITS:
        create_preview(split)


if __name__ == "__main__":
    main()
