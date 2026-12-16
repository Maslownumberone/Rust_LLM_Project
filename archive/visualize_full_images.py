
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image

from src.models.unet import UNet


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
)

PATCH_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "validation"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_unet_v2.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "reports"

# Исходные фотографии для анализа
SOURCE_IDS = ["09", "10", "11", "12", "13", "14"]

IMAGE_SIZE = 512
THRESHOLD = 0.5


def load_original_image(source_id):
    path = (
        DATA_ROOT
        / "validation"
        / "images"
        / f"{source_id}.jpg"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    return np.array(
        Image.open(path).convert("RGB")
    )


def load_original_mask(source_id):
    path = (
        DATA_ROOT
        / "validation"
        / "masks"
        / f"{source_id}.png"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    mask = np.array(
        Image.open(path).convert("RGB")
    )

    # Зелёный цвет означает коррозию
    binary_mask = np.all(
        mask == [61, 245, 61],
        axis=2
    )

    return binary_mask.astype(np.uint8)


def predict_full_image(model, source_id, device):

    prediction = np.zeros(
        (2048, 2048),
        dtype=np.uint8
    )

    for patch_index in range(16):

        patch_name = (
            f"{source_id}_{patch_index:02d}.png"
        )

        patch_path = (
            PATCH_ROOT
            / "images"
            / patch_name
        )

        if not patch_path.exists():
            raise FileNotFoundError(patch_path)

        image = np.array(
            Image.open(patch_path).convert("RGB")
        ).astype(np.float32) / 255.0

        # HWC -> CHW
        image = torch.from_numpy(
            image.transpose(2, 0, 1)
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(image)

            probabilities = torch.sigmoid(logits)

            pred = (
                probabilities >= THRESHOLD
            ).float()

        pred = (
            pred[0, 0]
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

        # Восстанавливаем расположение фрагмента
        row = patch_index // 4
        col = patch_index % 4

        y = row * IMAGE_SIZE
        x = col * IMAGE_SIZE

        prediction[
            y:y + IMAGE_SIZE,
            x:x + IMAGE_SIZE
        ] = pred

    return prediction


def create_error_overlay(image, true_mask, pred_mask):

    overlay = image.astype(np.float32) / 255.0

    tp = (true_mask == 1) & (pred_mask == 1)
    fp = (true_mask == 0) & (pred_mask == 1)
    fn = (true_mask == 1) & (pred_mask == 0)

    colors = np.zeros_like(overlay)

    colors[tp] = [0, 1, 0]
    colors[fp] = [1, 0, 0]
    colors[fn] = [0, 0.3, 1]

    errors = tp | fp | fn

    overlay[errors] = (
        0.5 * overlay[errors]
        + 0.5 * colors[errors]
    )

    return np.clip(overlay, 0, 1)

def calculate_full_metrics(true_mask, pred_mask):

    tp = np.sum(
        (true_mask == 1) & (pred_mask == 1)
    )

    fp = np.sum(
        (true_mask == 0) & (pred_mask == 1)
    )

    fn = np.sum(
        (true_mask == 1) & (pred_mask == 0)
    )

    tn = np.sum(
        (true_mask == 0) & (pred_mask == 0)
    )

    epsilon = 1e-7

    dice = (
        2 * tp
    ) / (
        2 * tp + fp + fn + epsilon
    )

    iou = tp / (
        tp + fp + fn + epsilon
    )

    precision = tp / (
        tp + fp + epsilon
    )

    recall = tp / (
        tp + fn + epsilon
    )

    return {
        "Dice": dice,
        "IoU": iou,
        "Precision": precision,
        "Recall": recall,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    }


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Устройство:", device)

    model = UNet().to(device)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    fig, axes = plt.subplots(
        len(SOURCE_IDS),
        4,
        figsize=(20, 6 * len(SOURCE_IDS))
    )

    for row, source_id in enumerate(SOURCE_IDS):

        print(f"\nОбрабатываем фотографию {source_id}")

        original = load_original_image(source_id)

        true_mask = load_original_mask(source_id)

        pred_mask = predict_full_image(
            model,
            source_id,
            device
        )

        overlay = create_error_overlay(
            original,
            true_mask,
            pred_mask
        )

        metrics = calculate_full_metrics(
            true_mask,
            pred_mask
        )

        print("\nМетрики фотографии", source_id)

        for name, value in metrics.items():
            if isinstance(value, float):
                print(f"{name}: {value:.4f}")
            else:
                print(f"{name}: {value}")

        true_percentage = true_mask.mean() * 100
        pred_percentage = pred_mask.mean() * 100

        print(
            f"Эталон: {true_percentage:.2f}% | "
            f"Предсказание: {pred_percentage:.2f}%"
        )

        axes[row, 0].imshow(original)
        axes[row, 0].set_title(
            f"Оригинал {source_id}.jpg"
        )

        axes[row, 1].imshow(
            true_mask,
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[row, 1].set_title(
            f"Ground Truth: {true_percentage:.2f}%"
        )

        axes[row, 2].imshow(
            pred_mask,
            cmap="gray",
            vmin=0,
            vmax=1
        )
        axes[row, 2].set_title(
            f"Prediction: {pred_percentage:.2f}%"
        )

        axes[row, 3].imshow(overlay)
        axes[row, 3].set_title("Карта ошибок")

        for col in range(4):
            axes[row, col].axis("off")

    plt.tight_layout()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "full_image_analysis_v2.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print("\nРезультат сохранён:", output_path)

    plt.show()


if __name__ == "__main__":
    main()
