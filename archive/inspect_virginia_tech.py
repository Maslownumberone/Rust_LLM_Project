
from pathlib import Path
from collections import Counter
import json

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Corrosion Condition State Classification"
)

SPLITS = ["Train", "Test"]


def inspect_split(split):

    print("\n" + "=" * 70)
    print(f"РАЗДЕЛ: {split}")
    print("=" * 70)

    base = DATA_ROOT / "original" / split

    images_dir = base / "images"
    masks_dir = base / "masks"
    json_dir = base / "json"

    image_files = sorted(
        images_dir.glob("*.jpeg"),
        key=lambda p: int(p.stem)
    )

    mask_files = sorted(
        masks_dir.glob("*.png"),
        key=lambda p: int(p.stem)
    )

    json_files = sorted(
        json_dir.glob("*.json"),
        key=lambda p: int(p.stem)
    )

    print(f"Изображений: {len(image_files)}")
    print(f"Масок:       {len(mask_files)}")
    print(f"JSON:        {len(json_files)}")

    image_names = {p.stem for p in image_files}
    mask_names = {p.stem for p in mask_files}
    json_names = {p.stem for p in json_files}

    print("\nПроверка соответствия файлов:")

    print("Изображения без масок:",
          sorted(image_names - mask_names)[:10])

    print("Изображения без JSON:",
          sorted(image_names - json_names)[:10])

    image_sizes = Counter()
    image_modes = Counter()
    mask_sizes = Counter()
    mask_modes = Counter()
    mask_colors = Counter()

    for path in image_files:

        with Image.open(path) as img:
            image_sizes[img.size] += 1
            image_modes[img.mode] += 1

    for path in mask_files:

        with Image.open(path) as img:

            mask_sizes[img.size] += 1
            mask_modes[img.mode] += 1

            array = np.asarray(img)

            if array.ndim == 2:
                colors = np.unique(array)
            else:
                colors = np.unique(
                    array.reshape(-1, array.shape[-1]),
                    axis=0
                )

            for color in colors:
                if isinstance(color, np.ndarray):
                    color = tuple(int(v) for v in color)
                else:
                    color = int(color)

                mask_colors[color] += 1

    print("\nРАЗМЕРЫ ИЗОБРАЖЕНИЙ:")
    print(image_sizes)

    print("\nЦВЕТОВЫЕ РЕЖИМЫ ИЗОБРАЖЕНИЙ:")
    print(image_modes)

    print("\nРАЗМЕРЫ МАСОК:")
    print(mask_sizes)

    print("\nЦВЕТОВЫЕ РЕЖИМЫ МАСОК:")
    print(mask_modes)

    print("\nУНИКАЛЬНЫЕ ЗНАЧЕНИЯ МАСОК:")
    print(mask_colors.most_common(50))

    # Исследуем один JSON
    if json_files:

        sample_path = json_files[0]

        with open(
            sample_path,
            "r",
            encoding="utf-8"
        ) as file:
            data = json.load(file)

        print("\nПРИМЕР JSON:")
        print(f"Файл: {sample_path.name}")

        print("Тип корневого объекта:", type(data).__name__)

        if isinstance(data, dict):

            print("Ключи JSON:")
            print(list(data.keys()))

            print("\nСодержимое JSON:")
            print(json.dumps(
                data,
                ensure_ascii=False,
                indent=2
            )[:5000])


def main():

    print("=" * 70)
    print("АНАЛИЗ VIRGINIA TECH")
    print("=" * 70)

    for split in SPLITS:
        inspect_split(split)

    print("\nАНАЛИЗ ЗАВЕРШЁН.")


if __name__ == "__main__":
    main()
