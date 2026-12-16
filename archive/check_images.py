
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image

DATASET_PATH = Path("data/raw")

image_files = sorted(DATASET_PATH.rglob("*.jpg"))
mask_files = sorted(DATASET_PATH.rglob("*.png"))

print("=" * 60)
print("ПРОВЕРКА ФОТОГРАФИЙ")
print("=" * 60)

image_sizes = Counter()
image_modes = Counter()

for path in image_files:
    with Image.open(path) as img:
        image_sizes[img.size] += 1
        image_modes[img.mode] += 1

print("\nРазмеры фотографий:")
for size, count in image_sizes.items():
    print(f"{size}: {count} файлов")

print("\nЦветовые режимы фотографий:")
for mode, count in image_modes.items():
    print(f"{mode}: {count} файлов")


print("\n" + "=" * 60)
print("ПРОВЕРКА МАСОК")
print("=" * 60)

mask_sizes = Counter()
mask_modes = Counter()

for path in mask_files:
    with Image.open(path) as mask:
        mask_sizes[mask.size] += 1
        mask_modes[mask.mode] += 1

print("\nРазмеры масок:")
for size, count in mask_sizes.items():
    print(f"{size}: {count} файлов")

print("\nРежимы масок:")
for mode, count in mask_modes.items():
    print(f"{mode}: {count} файлов")


print("\n" + "=" * 60)
print("АНАЛИЗ ПЕРВЫХ ТРЁХ МАСОК")
print("=" * 60)

for path in mask_files[:3]:
    with Image.open(path) as mask:
        pixels = np.array(mask)
        values = np.unique(pixels)

        print(f"\nФайл: {path.relative_to(DATASET_PATH)}")
        print(f"Размер: {mask.size}")
        print(f"Режим: {mask.mode}")
        print(f"Уникальные значения пикселей: {values[:30]}")
        print(f"Всего уникальных значений: {len(values)}")
