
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


def analyze(split):

    print(f"\n{'=' * 60}")
    print(f"РАЗДЕЛ: {split}")
    print("=" * 60)

    base = ROOT / "original" / split

    # Проверяем первые 5 JSON
    labels = Counter()

    json_files = sorted(
        (base / "json").glob("*.json"),
        key=lambda p: int(p.stem)
    )[:5]

    for path in json_files:

        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        for shape in data.get("shapes", []):
            labels[shape.get("label", "UNKNOWN")] += 1

    print("\nКЛАССЫ JSON:")
    for label, count in labels.items():
        print(label, count)

    # Проверяем только две маски
    mask_files = sorted(
        (base / "masks").glob("*.png"),
        key=lambda p: int(p.stem)
    )[:2]

    for path in mask_files:

        with Image.open(path) as mask:

            array = np.asarray(mask)

            values, counts = np.unique(
                array,
                return_counts=True
            )

            print(f"\nМАСКА: {path.name}")
            print("Размер:", mask.size)
            print("Режим:", mask.mode)
            print("Значения:", dict(zip(
                values.tolist(),
                counts.tolist()
            )))

            palette = mask.getpalette()

            if palette:
                print("Палитра:")

                for index in range(4):
                    start = index * 3
                    print(
                        index,
                        tuple(palette[start:start + 3])
                    )


def main():

    analyze("Train")
    analyze("Test")

    print("\nАНАЛИЗ ЗАВЕРШЁН")


if __name__ == "__main__":
    main()
