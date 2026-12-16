
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Corrosion Condition State Classification"
    / "original"
)

OUTPUT = (
    PROJECT_ROOT
    / "outputs"
    / "virginia_visual_check"
)

SAMPLES = {
    "Train": [0, 10, 50, 100, 200],
    "Test": [0, 5, 15, 25, 35],
}


def visualize(split, indices):

    base = ROOT / split

    for index in indices:

        image_path = base / "images" / f"{index}.jpeg"
        mask_path = base / "masks" / f"{index}.png"

        with Image.open(image_path) as img:
            image = np.asarray(img.convert("RGB"))

        with Image.open(mask_path) as img:
            original_mask = np.asarray(img)

        binary_mask = (
            original_mask > 0
        ).astype(np.uint8)

        if image.shape[:2] != binary_mask.shape:
            raise ValueError(
                f"Несовпадение размеров: {index}"
            )

        fig, axes = plt.subplots(1, 4, figsize=(20, 6))

        axes[0].imshow(image)
        axes[0].set_title("Original")

        axes[1].imshow(original_mask, cmap="viridis",
                       vmin=0, vmax=3)
        axes[1].set_title("Original mask: 0-3")

        axes[2].imshow(binary_mask, cmap="gray",
                       vmin=0, vmax=1)
        axes[2].set_title("Binary mask")

        axes[3].imshow(image)
        axes[3].imshow(
            binary_mask,
            cmap="Reds",
            alpha=0.4
        )
        axes[3].set_title("Overlay")

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"Virginia Tech {split} / {index}",
            fontsize=15
        )

        plt.tight_layout()

        output_dir = OUTPUT / split
        output_dir.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            output_dir / f"{index}.png",
            dpi=120,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(f"Сохранено: {split}/{index}.png")


def main():

    for split, indices in SAMPLES.items():
        visualize(split, indices)

    print("\nВизуализация завершена.")


if __name__ == "__main__":
    main()
