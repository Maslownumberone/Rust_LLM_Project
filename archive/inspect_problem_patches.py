
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validation"
    / "images"
)

MASK_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validation"
    / "masks"
)

# Проблемные индексы из анализа
problem_indices = [
    21,
    109,
    123,
    127,
    137,
    138,
    144,
    145,
    146,
    147,
    156,
    157,
    162,
    163,
    166,
    167,
    170,
    171,
    174,
    192,
    200,
    203,
    205,
    221,
    238
]

# Список должен быть отсортирован так же,
# как файлы в CorrosionDataset.
image_paths = sorted(
    p for p in IMAGE_DIR.iterdir()
    if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
)

mask_paths = sorted(
    p for p in MASK_DIR.iterdir()
    if p.suffix.lower() in [".png", ".jpg", ".jpeg"]
)

print("Количество фотографий:", len(image_paths))
print("Количество масок:", len(mask_paths))

if len(image_paths) != len(mask_paths):
    raise RuntimeError("Количество фотографий и масок не совпадает")

print("\nПРОБЛЕМНЫЕ ФРАГМЕНТЫ")
print("=" * 70)

for index in problem_indices:

    if index >= len(image_paths):
        print(f"Индекс {index} отсутствует")
        continue

    image_path = image_paths[index]
    mask_path = mask_paths[index]

    if image_path.stem != mask_path.stem:
        print(
            f"ОШИБКА СОПОСТАВЛЕНИЯ: "
            f"{image_path.name} / {mask_path.name}"
        )
        continue

    print(
        f"Индекс {index:3d} | "
        f"Фото: {image_path.name} | "
        f"Маска: {mask_path.name}"
    )
