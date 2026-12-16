
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
)

# Изображения с минимальной и максимальной долей коррозии
cases = [
    ("train", "04"),
    ("train", "66"),
    ("train", "70"),
    ("train", "73"),
    ("train", "74"),
    ("train", "75"),
    ("validation", "03"),
]

for split, name in cases:
    image_path = DATASET_ROOT / split / "images" / f"{name}.jpg"
    mask_path = DATASET_ROOT / split / "masks" / f"{name}.png"

    image = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("RGB"))

    corrosion_mask = np.all(
        mask == np.array([61, 245, 61]),
        axis=2
    )

    percentage = corrosion_mask.mean() * 100

    overlay = image.copy()
    overlay[corrosion_mask] = (
        0.5 * image[corrosion_mask]
        + 0.5 * np.array([61, 245, 61])
    ).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image)
    axes[0].set_title("Original")

    axes[1].imshow(mask)
    axes[1].set_title("Ground Truth")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"{split}/{name} | Corrosion: {percentage:.2f}%"
    )

    plt.tight_layout()
    plt.show()
