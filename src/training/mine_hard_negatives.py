
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.models.unet import UNet


# ============================================================
# НАСТРОЙКИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = (
    PROJECT_ROOT / "data" / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" / "checkpoints"
    / "best_unet_v4.pth"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "hard_negatives_v4"

THRESHOLD = 0.8

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PATCH_SIZE = 512
BATCH_SIZE = 4
THRESHOLD = 0.8

# Сколько наиболее проблемных патчей сохранить
TOP_K = 30

# Исключаем фотографии, которые ранее исключили
EXCLUDED_IMAGES = {"73", "74", "75"}


# ============================================================
# ЗАГРУЗКА МОДЕЛИ
# ============================================================

def load_model():
    model = UNet().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    return model


# ============================================================
# ЗАГРУЗКА ДАННЫХ
# ============================================================

def load_image_and_mask(image_path, mask_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    with Image.open(mask_path) as source:
        mask = source.convert("L")

    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    mask_array = (
        np.asarray(mask, dtype=np.uint8) > 0
    )

    return image_array, mask_array


# ============================================================
# РАЗБИЕНИЕ ИЗОБРАЖЕНИЯ НА ПАТЧИ
# ============================================================

def create_patches(image):
    height, width, _ = image.shape

    if height % PATCH_SIZE != 0 or width % PATCH_SIZE != 0:
        raise ValueError(
            f"Неподдерживаемый размер изображения: {width}x{height}"
        )

    patches = []
    coordinates = []

    for y in range(0, height, PATCH_SIZE):
        for x in range(0, width, PATCH_SIZE):
            patch = image[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            patch = np.transpose(patch, (2, 0, 1))

            patches.append(patch)
            coordinates.append((x, y))

    return np.asarray(patches, dtype=np.float32), coordinates


# ============================================================
# ПРЕДСКАЗАНИЕ
# ============================================================

@torch.inference_mode()
def predict_patches(model, patches):
    predictions = []

    for start in range(0, len(patches), BATCH_SIZE):
        batch = torch.from_numpy(
            patches[start:start + BATCH_SIZE]
        ).to(DEVICE)

        logits = model(batch)
        probabilities = torch.sigmoid(logits)

        predictions.append(
            probabilities.squeeze(1).cpu().numpy()
        )

    return np.concatenate(predictions, axis=0)


# ============================================================
# СОХРАНЕНИЕ ПРОБЛЕМНОГО ПАТЧА
# ============================================================

def save_hard_negative(
    image_patch,
    target_patch,
    prediction_patch,
    image_name,
    x,
    y,
    rank,
    false_positive_ratio
):
    folder = OUTPUT_DIR / f"rank_{rank:02d}"
    folder.mkdir(parents=True, exist_ok=True)

    # Исходный участок
    # CHW -> HWC для корректного сохранения через Pillow

    image_patch = np.transpose(
        image_patch,
        (1, 2, 0)
    )

    original = np.clip(
        image_patch * 255,
        0,
        255
    ).astype(np.uint8)

    Image.fromarray(original).save(
        folder / "image.png"
    )

    # Эталонная маска
    Image.fromarray(
        target_patch.astype(np.uint8) * 255
    ).save(folder / "ground_truth.png")

    # Предсказанная маска
    Image.fromarray(
        prediction_patch.astype(np.uint8) * 255
    ).save(folder / "prediction.png")

    # Красным показываем ложные срабатывания
    false_positive = prediction_patch & ~target_patch

    error_map = np.zeros(
        (*target_patch.shape, 3),
        dtype=np.uint8
    )

    error_map[false_positive] = [255, 0, 0]

    true_positive = prediction_patch & target_patch
    false_negative = ~prediction_patch & target_patch

    error_map[true_positive] = [0, 255, 0]
    error_map[false_negative] = [0, 0, 255]

    Image.fromarray(error_map).save(
        folder / "errors.png"
    )

    # Наложение предсказания на оригинал
    overlay = original.copy()

    overlay[false_positive] = (
        overlay[false_positive] * 0.5
        + np.array([255, 0, 0]) * 0.5
    ).astype(np.uint8)

    Image.fromarray(overlay).save(
        folder / "overlay.png"
    )

    # Информация о патче
    info = (
        f"Source image: {image_name}\n"
        f"Coordinates: x={x}, y={y}\n"
        f"False positive ratio: {false_positive_ratio:.4f}\n"
    )

    (folder / "info.txt").write_text(
        info,
        encoding="utf-8"
    )


# ============================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():
    print(f"Устройство: {DEVICE}")
    print(f"Порог: {THRESHOLD}")

    images_dir = DATA_ROOT / "train" / "images"
    masks_dir = DATA_ROOT / "train" / "masks"

    image_files = sorted(images_dir.glob("*.jpg"))

    image_files = [
        path for path in image_files
        if path.stem not in EXCLUDED_IMAGES
    ]

    if not image_files:
        raise RuntimeError("Обучающие изображения не найдены")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = load_model()

    candidates = []

    for image_number, image_path in enumerate(
        image_files, start=1
    ):
        mask_path = masks_dir / f"{image_path.stem}.png"

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        image, target = load_image_and_mask(
            image_path,
            mask_path
        )

        patches, coordinates = create_patches(image)

        probabilities = predict_patches(
            model,
            patches
        )

        predictions = probabilities >= THRESHOLD

        for index, (x, y) in enumerate(coordinates):
            prediction_patch = predictions[index]
            target_patch = target[
                y:y + PATCH_SIZE,
                x:x + PATCH_SIZE
            ]

            clean_pixels = np.count_nonzero(~target_patch)

            false_positive = (
                prediction_patch & ~target_patch
            )

            fp_count = np.count_nonzero(false_positive)

            if clean_pixels == 0:
                continue

            fp_ratio = fp_count / clean_pixels

            if fp_count > 0:
                candidates.append({
                    "image_name": image_path.name,
                    "image_patch": patches[index],
                    "target_patch": target_patch.copy(),
                    "prediction_patch": prediction_patch.copy(),
                    "x": x,
                    "y": y,
                    "fp_count": fp_count,
                    "fp_ratio": fp_ratio,
                })

        print(
            f"{image_number}/{len(image_files)} "
            f"Обработано: {image_path.name}"
        )

    # Минимальное количество ложноположительных пикселей
    MIN_FP_PIXELS = 5000

    # Оставляем только существенные ошибки
    filtered_candidates = [
        item for item in candidates
        if item["fp_count"] >= MIN_FP_PIXELS
    ]

    # Сортируем по абсолютному количеству ошибок
    filtered_candidates.sort(
        key=lambda item: item["fp_count"],
        reverse=True
    )

    selected = filtered_candidates[:TOP_K]

    print("\nТОП СЛОЖНЫХ ОТРИЦАТЕЛЬНЫХ ПРИМЕРОВ")
    print("-" * 65)

    for rank, item in enumerate(selected, start=1):
        save_hard_negative(
            item["image_patch"],
            item["target_patch"],
            item["prediction_patch"],
            item["image_name"],
            item["x"],
            item["y"],
            rank,
            item["fp_ratio"]
        )

        print(
            f"{rank:02d}. {item['image_name']} "
            f"| x={item['x']}, y={item['y']} "
            f"| FP: {item['fp_count']} "
            f"| FP ratio: {item['fp_ratio']:.4f}"
        )

    print("\nАнализ завершён.")
    print(f"Найдено проблемных патчей: {len(candidates)}")
    print(f"Сохранено: {len(selected)}")
    print(f"Результаты: {OUTPUT_DIR}")

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
