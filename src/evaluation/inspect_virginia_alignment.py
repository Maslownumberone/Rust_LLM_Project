
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image

from src.models.unet_resnet34 import UNetResNet34


PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_DIR = (
    PROJECT_ROOT
    / "data/processed_v8/train/images"
)

MASK_DIR = (
    PROJECT_ROOT
    / "data/processed_v8/train/masks"
)

CHECKPOINT = (
    PROJECT_ROOT
    / "models/checkpoints/"
    / "best_unet_resnet34_normalized.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs/virginia_alignment_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SAMPLES = [
    "virginia_27_019.png",
    "virginia_225_053.png",
    "virginia_225_057.png",
    "virginia_210_002.png",
    "virginia_229_004.png",
]

THRESHOLD = 0.55

MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


def load_model():

    model = UNetResNet34(
        pretrained=False
    ).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get("state_dict", checkpoint)
    )

    if any(key.startswith("module.") for key in state_dict):
        state_dict = {
            key.removeprefix("module."): value
            for key, value in state_dict.items()
        }

    model.load_state_dict(state_dict)
    model.eval()

    return model


def main():

    model = load_model()

    mean = MEAN.to(DEVICE)
    std = STD.to(DEVICE)

    for filename in SAMPLES:

        image_path = IMAGE_DIR / filename
        mask_path = MASK_DIR / filename

        print("\nОбработка:", filename)

        if not image_path.exists() or not mask_path.exists():
            print("Файл изображения или маски отсутствует")
            continue

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        with Image.open(mask_path) as img:
            mask = img.convert("L")

        if image.size != mask.size:
            raise ValueError(
                f"Размеры не совпадают: {filename}"
            )

        image_np = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        target = (
            np.asarray(mask, dtype=np.uint8) > 0
        )

        image_tensor = torch.from_numpy(
            image_np.transpose(2, 0, 1).copy()
        ).unsqueeze(0).to(DEVICE)

        normalized = (image_tensor - mean) / std

        with torch.inference_mode():

            logits = model(normalized)

            probability = torch.sigmoid(
                logits
            )[0, 0].cpu().numpy()

        prediction = probability >= THRESHOLD

        overlay = image_np.copy()

        # Зелёный — Ground Truth.
        overlay[target] = (
            overlay[target] * 0.45
            + np.array([0.0, 1.0, 0.0]) * 0.55
        )

        # Красный — предсказанная коррозия.
        overlay[prediction] = (
            overlay[prediction] * 0.45
            + np.array([1.0, 0.0, 0.0]) * 0.55
        )

        fig, axes = plt.subplots(
            2, 3,
            figsize=(18, 11)
        )

        axes[0, 0].imshow(image_np)
        axes[0, 0].set_title("Original")

        axes[0, 1].imshow(target, cmap="gray")
        axes[0, 1].set_title("Ground Truth")

        axes[0, 2].imshow(overlay)
        axes[0, 2].set_title(
            "Overlay: GT green / Prediction red"
        )

        heatmap = axes[1, 0].imshow(
            probability,
            cmap="jet",
            vmin=0,
            vmax=1
        )
        axes[1, 0].set_title("Probability map")

        fig.colorbar(
            heatmap,
            ax=axes[1, 0]
        )

        axes[1, 1].imshow(
            prediction,
            cmap="gray"
        )
        axes[1, 1].set_title(
            f"Prediction threshold={THRESHOLD}"
        )

        axes[1, 2].imshow(image_np)
        axes[1, 2].imshow(
            np.ma.masked_where(
                ~target,
                target
            ),
            cmap="Greens",
            alpha=0.45
        )
        axes[1, 2].set_title("GT on original")

        for ax in axes.flat:
            ax.axis("off")

        plt.suptitle(filename)
        plt.tight_layout()

        output_path = OUTPUT_DIR / (
            Path(filename).stem + "_audit.png"
        )

        plt.savefig(
            output_path,
            dpi=130,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(
            f"GT: {target.mean() * 100:.2f}% | "
            f"Prediction: {prediction.mean() * 100:.2f}% | "
            f"Mean probability: {probability.mean():.4f}"
        )

    print("\nРезультаты сохранены:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
