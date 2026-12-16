
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MASK_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed_v8"
    / "train"
    / "masks"
)

SAMPLES = [
    "virginia_27_019.png",
    "virginia_225_053.png",
    "virginia_225_057.png",
    "virginia_210_002.png",
    "virginia_229_004.png",
]

for filename in SAMPLES:

    path = MASK_DIR / filename

    print("\n" + "=" * 60)
    print(filename)

    if not path.exists():
        print("Файл не найден:", path)
        continue

    with Image.open(path) as img:

        print("Original PIL mode:", img.mode)
        print("Original size:", img.size)

        original = np.asarray(img)

        print("Original shape:", original.shape)
        print("Original dtype:", original.dtype)

        if original.ndim == 2:

            values, counts = np.unique(
                original,
                return_counts=True
            )

            print("Original unique values:")

            for value, count in zip(values, counts):
                print(
                    f"  {value}: {count} "
                    f"({count / original.size * 100:.3f}%)"
                )

        elif original.ndim == 3:

            colors, counts = np.unique(
                original.reshape(-1, original.shape[-1]),
                axis=0,
                return_counts=True
            )

            print("Original unique colors:")

            for color, count in zip(colors, counts):
                print(
                    f"  {tuple(color)}: {count} "
                    f"({count / original.shape[0] / original.shape[1] * 100:.3f}%)"
                )

        converted = np.asarray(
            img.convert("L"),
            dtype=np.uint8
        )

        print("\nAfter convert('L'):")

        values, counts = np.unique(
            converted,
            return_counts=True
        )

        for value, count in zip(values, counts):
            print(
                f"  {value}: {count} "
                f"({count / converted.size * 100:.3f}%)"
            )

        binary = converted > 0

        print(
            "\nBinary corrosion percentage:",
            round(binary.mean() * 100, 3),
            "%"
        )
