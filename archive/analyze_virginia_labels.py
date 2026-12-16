
from pathlib import Path
from collections import Counter
import json

import numpy as np
from PIL import Image


ROOT = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "raw"
    / "Corrosion Condition State Classification"
)

SPLITS = ["Train", "Test"]


def analyze_split(split):

    print("\n" + "=" * 70)
    print(f"{split.upper()}")
    print("=" * 70)

    base = ROOT / "original" / split

    json_dir = base / "json"
    masks_dir = base / "masks"

    labels = Counter()
    shape_types = Counter()
    mask_values = Counter()
    palette_info = {}

    for json_path in sorted(
        json_dir.glob("*.json"),
        key=lambda p: int(p.stem)
    ):

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for shape in data.get("shapes", []):

            labels[shape.get("label", "UNKNOWN")] += 1

            shape_types[
                shape.get("shape_type", "UNKNOWN")
            ] += 1

    for mask_path in sorted(
        masks_dir.glob("*.png"),
        key=lambda p: int(p.stem)
    ):

        with Image.open(mask_path) as mask:

            array = np.asarray(mask)

            values, counts = np.unique(
                array,
                return_counts=True
            )

            for value, count in zip(values, counts):
                mask_values[int(value)] += int(count)

            if not palette_info:

                palette = mask.getpalette()

                if palette is not None:

                    for index in range(4):

                        start = index * 3

                        rgb = tuple(
                            palette[start:start + 3]
                        )

                        palette_info[index] = rgb

    print("\nКЛАССЫ JSON:")
    for label, count in labels.most_common():
        print(f"{label}: {count}")

    print("\nТИПЫ АННОТАЦИЙ:")
    for shape_type, count in shape_types.items():
        print(f"{shape_type}: {count}")

    print("\nПАЛИТРА МАСОК:")
    for index, color in palette_info.items():
        print(f"Индекс {index}: RGB {color}")

    print("\nКОЛИЧЕСТВО ПИКСЕЛЕЙ:")
    total = sum(mask_values.values())

    for value, count in sorted(mask_values.items()):

        percentage = count / total * 100

        print(
            f"Значение {value}: "
            f"{count:,} пикселей "
            f"({percentage:.3f}%)"
        )


def main():

    for split in SPLITS:
        analyze_split(split)

    print("\nАНАЛИЗ ЗАВЕРШЁН.")


if __name__ == "__main__":
    main()
