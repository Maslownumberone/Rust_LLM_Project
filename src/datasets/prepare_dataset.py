
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
)

OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed"

SPLITS = ["train", "validation", "test"]

PATCH_SIZE = 512

CORROSION_COLOR = np.array([61, 245, 61])

# Изображения, которые пока не используем
EXCLUDED_IMAGES = {
    "train": {"73", "74", "75"},
    "validation": set(),
    "test": set(),
}


def create_binary_mask(mask: Image.Image) -> np.ndarray:
    """Преобразует цветную маску в бинарную."""

    mask_array = np.array(mask.convert("RGB"))

    corrosion_pixels = np.all(
        mask_array == CORROSION_COLOR,
        axis=2
    )

    return corrosion_pixels.astype(np.uint8)


def save_patches(image: Image.Image, mask: np.ndarray,
                 split: str, image_name: str) -> int:
    """Нарезает изображение и маску на одинаковые фрагменты."""

    image_array = np.array(image.convert("RGB"))

    height, width = mask.shape
    patch_number = 0

    for y in range(0, height, PATCH_SIZE):
        for x in range(0, width, PATCH_SIZE):

            image_patch = image_array[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            mask_patch = mask[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            # Пропускаем неполные фрагменты
            if (
                image_patch.shape[:2] != (PATCH_SIZE, PATCH_SIZE)
                or mask_patch.shape != (PATCH_SIZE, PATCH_SIZE)
            ):
                continue

            patch_name = f"{image_name}_{patch_number:02d}"

            image_output = OUTPUT_ROOT / split / "images"
            mask_output = OUTPUT_ROOT / split / "masks"

            image_output.mkdir(parents=True, exist_ok=True)
            mask_output.mkdir(parents=True, exist_ok=True)

            Image.fromarray(image_patch).save(
                image_output / f"{patch_name}.png"
            )

            Image.fromarray(mask_patch * 255).save(
                mask_output / f"{patch_name}.png"
            )

            patch_number += 1

    return patch_number


def process_split(split: str) -> tuple[int, int]:
    """Обрабатывает один раздел датасета."""

    images_dir = DATASET_ROOT / split / "images"
    masks_dir = DATASET_ROOT / split / "masks"

    image_files = sorted(images_dir.glob("*.jpg"))

    processed_images = 0
    total_patches = 0

    print(f"\nОбработка раздела: {split}")

    for image_path in image_files:

        image_name = image_path.stem

        if image_name in EXCLUDED_IMAGES[split]:
            print(f"Пропуск {image_name}: исключено из датасета")
            continue

        mask_path = masks_dir / f"{image_name}.png"

        if not mask_path.exists():
            print(f"Ошибка: отсутствует маска для {image_name}")
            continue

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        with Image.open(mask_path) as source:
            mask_image = source.convert("RGB")

        if image.size != mask_image.size:
            print(f"Ошибка: размеры не совпадают — {image_name}")
            continue

        binary_mask = create_binary_mask(mask_image)

        patches = save_patches(
            image,
            binary_mask,
            split,
            image_name
        )

        processed_images += 1
        total_patches += patches

        print(
            f"{image_name}: создано фрагментов — {patches}"
        )

    print(f"\nИтого для {split}:")
    print(f"Обработано изображений: {processed_images}")
    print(f"Создано фрагментов: {total_patches}")

    return processed_images, total_patches


def main():
    print("ПОДГОТОВКА ДАТАСЕТА")

    total_images = 0
    total_patches = 0

    for split in SPLITS:
        images, patches = process_split(split)

        total_images += images
        total_patches += patches

    print("\nПОДГОТОВКА ЗАВЕРШЕНА")
    print(f"Всего обработано изображений: {total_images}")
    print(f"Всего создано фрагментов: {total_patches}")
    print(f"Результат сохранён в: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
