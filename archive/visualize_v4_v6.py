from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.models.unet import UNet

# ============================================================
# НАСТРОЙКИ
# ============================================================



DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
    / "validation"
)

CHECKPOINTS = {
    "v4": PROJECT_ROOT / "models/checkpoints/best_unet_v4.pth",
    "v6": PROJECT_ROOT / "models/checkpoints/best_unet_v6.pth",
}

THRESHOLDS = {
    "v4": 0.80,
    "v6": 0.85,
}

IMAGE_NAMES = [
    "08.jpg",
    "09.jpg",
    "11.jpg",
    "12.jpg",
    "15.jpg",
]

PATCH_SIZE = 512
BATCH_SIZE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "visual_comparison_v4_v6"
)


# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================

def load_model(checkpoint_path):

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Не найден checkpoint: {checkpoint_path}"
        )

    model = UNet().to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    return model


# ============================================================
# ЗАГРУЗКА ИЗОБРАЖЕНИЯ И МАСКИ
# ============================================================

def load_image_and_mask(image_path, mask_path):

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    with Image.open(mask_path) as source:
        mask = source.convert("L")

    image_array = (
        np.asarray(image, dtype=np.float32) / 255.0
    )

    mask_array = np.asarray(
        mask,
        dtype=np.uint8,
    )

    mask_array = (mask_array > 0).astype(np.uint8)

    if image_array.shape[:2] != mask_array.shape:
        raise ValueError(
            f"Размеры изображения и маски не совпадают: "
            f"{image_path.name}"
        )

    return image_array, mask_array


# ============================================================
# РАЗБИЕНИЕ НА PATCHES
# ============================================================

def create_patches(image):

    height, width, _ = image.shape

    if (
        height % PATCH_SIZE != 0
        or width % PATCH_SIZE != 0
    ):
        raise ValueError(
            f"Изображение {width}x{height} "
            f"не делится на {PATCH_SIZE}"
        )

    patches = []

    for y in range(0, height, PATCH_SIZE):
        for x in range(0, width, PATCH_SIZE):

            patch = image[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE,
            ]

            patch = np.transpose(
                patch,
                (2, 0, 1),
            )

            patches.append(patch)

    return np.asarray(patches, dtype=np.float32)


# ============================================================
# ПРЕДСКАЗАНИЕ
# ============================================================

@torch.inference_mode()
def predict_image(model, image):

    patches = create_patches(image)
    predictions = []

    for start in range(0, len(patches), BATCH_SIZE):

        batch = torch.from_numpy(
            patches[start:start + BATCH_SIZE]
        ).to(
            DEVICE,
            non_blocking=True,
        )

        logits = model(batch)
        probabilities = torch.sigmoid(logits)

        predictions.append(
            probabilities.squeeze(1).cpu().numpy()
        )

    predictions = np.concatenate(
        predictions,
        axis=0,
    )

    height, width, _ = image.shape

    probability_map = np.zeros(
        (height, width),
        dtype=np.float32,
    )

    patch_index = 0

    for y in range(0, height, PATCH_SIZE):
        for x in range(0, width, PATCH_SIZE):

            probability_map[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE,
            ] = predictions[patch_index]

            patch_index += 1

    return probability_map


# ============================================================
# МЕТРИКИ
# ============================================================

def calculate_metrics(prediction, target):

    prediction = prediction.astype(bool)
    target = target.astype(bool)

    tp = np.logical_and(prediction, target).sum()
    fp = np.logical_and(prediction, ~target).sum()
    fn = np.logical_and(~prediction, target).sum()

    eps = 1e-7

    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "pred_percent": float(prediction.mean() * 100),
        "gt_percent": float(target.mean() * 100),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


# ============================================================
# СОХРАНЕНИЕ ИЗОБРАЖЕНИЙ
# ============================================================

def save_rgb(array, path):

    array = np.clip(array, 0, 255).astype(np.uint8)

    Image.fromarray(array, mode="RGB").save(path)


def make_overlay(image, prediction):

    """
    Наложение предсказанной коррозии:
    красный цвет — модель обнаружила коррозию.
    """

    result = image.copy()

    red = np.zeros_like(result)
    red[:, :, 0] = 255

    mask = prediction.astype(bool)

    result[mask] = (
        result[mask] * 0.50
        + red[mask] * 0.50
    )

    return result


def make_error_map(prediction, target):

    """
    TP — зелёный: коррозия найдена правильно.
    FP — красный: ложное обнаружение.
    FN — синий: пропущенная коррозия.
    TN — чёрный: фон распознан правильно.
    """

    prediction = prediction.astype(bool)
    target = target.astype(bool)

    result = np.zeros(
        (*target.shape, 3),
        dtype=np.uint8,
    )

    tp = prediction & target
    fp = prediction & ~target
    fn = ~prediction & target

    result[tp] = [0, 220, 0]
    result[fp] = [255, 0, 0]
    result[fn] = [0, 100, 255]

    return result


def make_probability_map(probabilities):

    """
    Карта вероятностей от 0 до 255.
    """

    grayscale = (
        np.clip(probabilities, 0, 1) * 255
    ).astype(np.uint8)

    return np.asarray(
        Image.fromarray(grayscale, mode="L").convert("RGB")
    )


# ============================================================
# СОЗДАНИЕ СРАВНИТЕЛЬНОЙ КАРТИНКИ
# ============================================================

def create_comparison_sheet(
    image,
    target,
    predictions,
    probabilities,
    metrics,
    image_name,
    output_path,
):

    panels = []

    panels.append(("Original", image))
    panels.append(("Ground Truth", target * 255))

    for model_name in ["v4", "v6"]:

        prediction = predictions[model_name]
        model_metrics = metrics[model_name]

        panels.append((
            f"{model_name.upper()} Overlay",
            make_overlay(image, prediction) * 255,
        ))

        panels.append((
            f"{model_name.upper()} Errors",
            make_error_map(prediction, target),
        ))

        panels.append((
            f"{model_name.upper()} Probability",
            make_probability_map(
                probabilities[model_name]
            ),
        ))

    panel_width = 512
    panel_height = 512
    header_height = 40

    columns = 3
    rows = 4

    canvas = Image.new(
        "RGB",
        (
            columns * panel_width,
            rows * (panel_height + header_height),
        ),
        (35, 35, 35),
    )

    draw = ImageDraw.Draw(canvas)

    for index, (name, panel) in enumerate(panels):

        row = index // columns
        column = index % columns

        x = column * panel_width
        y = row * (panel_height + header_height)

        panel_image = Image.fromarray(
            np.asarray(panel, dtype=np.uint8)
        ).resize((panel_width, panel_height))

        draw.text(
            (x + 10, y + 10),
            name,
            fill=(255, 255, 255),
        )

        canvas.paste(
            panel_image,
            (x, y + header_height),
        )

    # Информация о метриках
    info_y = rows * (panel_height + header_height) - 35

    canvas = canvas.crop((
        0,
        0,
        columns * panel_width,
        info_y + 120,
    ))

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (10, info_y),
        f"Image: {image_name}",
        fill=(255, 255, 255),
    )

    for index, model_name in enumerate(["v4", "v6"]):

        m = metrics[model_name]

        text = (
            f"{model_name.upper()} | "
            f"Threshold: {THRESHOLDS[model_name]:.2f} | "
            f"Dice: {m['dice']:.4f} | "
            f"IoU: {m['iou']:.4f} | "
            f"P: {m['precision']:.4f} | "
            f"R: {m['recall']:.4f} | "
            f"Pred: {m['pred_percent']:.2f}%"
        )

        draw.text(
            (10, info_y + 25 + index * 25),
            text,
            fill=(255, 255, 255),
        )

    canvas.save(output_path)


# ============================================================
# ОБРАБОТКА ОДНОГО ИЗОБРАЖЕНИЯ
# ============================================================

def process_image(
    image_name,
    models,
):

    image_path = DATA_ROOT / "images" / image_name

    mask_path = (
        DATA_ROOT
        / "masks"
        / f"{Path(image_name).stem}.png"
    )

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    image, target = load_image_and_mask(
        image_path,
        mask_path,
    )

    predictions = {}
    probabilities = {}
    metrics = {}

    for model_name, model in models.items():

        print(
            f"Обработка {image_name}: "
            f"модель {model_name.upper()}"
        )

        probability_map = predict_image(
            model,
            image,
        )

        prediction = (
            probability_map >= THRESHOLDS[model_name]
        ).astype(np.uint8)

        probabilities[model_name] = probability_map
        predictions[model_name] = prediction

        metrics[model_name] = calculate_metrics(
            prediction,
            target,
        )

    image_output_dir = OUTPUT_DIR / Path(image_name).stem
    image_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Исходное изображение и Ground Truth
    save_rgb(
        image * 255,
        image_output_dir / "original.png",
    )

    save_rgb(
        np.repeat(
            (target * 255)[:, :, None],
            3,
            axis=2,
        ),
        image_output_dir / "ground_truth.png",
    )

    for model_name in ["v4", "v6"]:

        prediction = predictions[model_name]

        save_rgb(
            make_overlay(image, prediction) * 1,
            image_output_dir / f"{model_name}_overlay.png",
        )

        save_rgb(
            make_error_map(prediction, target),
            image_output_dir / f"{model_name}_errors.png",
        )

        save_rgb(
            make_probability_map(
                probabilities[model_name]
            ),
            image_output_dir / f"{model_name}_probability.png",
        )

        Image.fromarray(
            prediction * 255,
            mode="L",
        ).save(
            image_output_dir / f"{model_name}_prediction.png"
        )

    create_comparison_sheet(
        image,
        target,
        predictions,
        probabilities,
        metrics,
        image_name,
        image_output_dir / "comparison.png",
    )

    print(f"\nРезультаты для {image_name}:")

    for model_name in ["v4", "v6"]:

        m = metrics[model_name]

        print(
            f"{model_name.upper()}: "
            f"Dice={m['dice']:.4f}, "
            f"IoU={m['iou']:.4f}, "
            f"Precision={m['precision']:.4f}, "
            f"Recall={m['recall']:.4f}, "
            f"Pred={m['pred_percent']:.2f}%, "
            f"GT={m['gt_percent']:.2f}%"
        )

    return metrics


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("ВИЗУАЛЬНОЕ СРАВНЕНИЕ U-NET V4 И V6")
    print("=" * 70)

    print(f"Устройство: {DEVICE}")
    print(f"Порог v4: {THRESHOLDS['v4']}")
    print(f"Порог v6: {THRESHOLDS['v6']}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    models = {}

    for model_name, checkpoint_path in CHECKPOINTS.items():

        print(f"\nЗагрузка модели {model_name.upper()}")

        models[model_name] = load_model(
            checkpoint_path
        )

    all_metrics = {}

    for image_name in IMAGE_NAMES:

        print("\n" + "=" * 70)

        all_metrics[image_name] = process_image(
            image_name,
            models,
        )

    print("\n" + "=" * 70)
    print("ОБРАБОТКА ЗАВЕРШЕНА")
    print(f"Результаты сохранены в:\n{OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
