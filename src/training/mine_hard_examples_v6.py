
from pathlib import Path
import csv
import numpy as np
from PIL import Image

import torch
from src.models.unet import UNet


# --------------------------------------------------
# НАСТРОЙКИ
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TRAIN_IMAGES = (
    PROJECT_ROOT
    / "data/raw/corrosion-in-industrial-complexes-in-ostrava/train/images"
)

TRAIN_MASKS = (
    PROJECT_ROOT
    / "data/raw/corrosion-in-industrial-complexes-in-ostrava/train/masks"
)

CHECKPOINT = PROJECT_ROOT / "models/checkpoints/best_unet_v4.pth"

OUTPUT_DIR = PROJECT_ROOT / "results/hard_examples_v6"

PATCH_SIZE = 512
THRESHOLD = 0.8

MAX_NEGATIVES = 30
MAX_POSITIVES = 30
MAX_PER_IMAGE = 3

# Минимальное число ошибочных пикселей,
# чтобы патч считался кандидатом.
MIN_ERROR_PIXELS = 500

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# ЗАГРУЗКА МОДЕЛИ
# --------------------------------------------------

def load_model():
    model = UNet(in_channels=3, out_channels=1)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=False
    )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# ЧТЕНИЕ ИЗОБРАЖЕНИЙ И МАСОК
# --------------------------------------------------

def load_image(path):
    image = Image.open(path).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def load_mask(path):
    mask = Image.open(path).convert("RGB")
    mask = np.asarray(mask)

    # В исходной разметке коррозия обозначена зелёным.
    # Чёрный цвет — фон.
    return mask[:, :, 1] > 0


def image_to_tensor(image):
    array = image.astype(np.float32) / 255.0
    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    return tensor.to(DEVICE)


# --------------------------------------------------
# СОХРАНЕНИЕ РЕЗУЛЬТАТОВ
# --------------------------------------------------

def save_candidate(candidate, category, rank):
    image = candidate["image"]
    gt = candidate["gt"]
    pred = candidate["pred"]

    folder = (
        OUTPUT_DIR
        / category
        / f"rank_{rank:02d}_{candidate['name']}"
    )
    folder.mkdir(parents=True, exist_ok=True)

    Image.fromarray(image).save(folder / "image.png")

    gt_image = (gt.astype(np.uint8) * 255)
    pred_image = (pred.astype(np.uint8) * 255)

    Image.fromarray(gt_image).save(folder / "ground_truth.png")
    Image.fromarray(pred_image).save(folder / "prediction.png")

    # Цветовая карта:
    # зелёный — TP
    # красный — FP
    # синий — FN
    # чёрный — TN

    errors = np.zeros((*gt.shape, 3), dtype=np.uint8)

    tp = gt & pred
    fp = (~gt) & pred
    fn = gt & (~pred)

    errors[tp] = [0, 255, 0]
    errors[fp] = [255, 0, 0]
    errors[fn] = [0, 0, 255]

    Image.fromarray(errors).save(folder / "errors.png")

    # Наложение ошибок на исходное изображение.
    overlay = image.astype(np.float32).copy()

    colors = np.zeros_like(overlay)
    colors[tp] = [0, 255, 0]
    colors[fp] = [255, 0, 0]
    colors[fn] = [0, 0, 255]

    active = tp | fp | fn
    overlay[active] = (
        0.55 * overlay[active]
        + 0.45 * colors[active]
    )

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(folder / "overlay.png")

    info = (
        f"Source image: {candidate['source']}\n"
        f"Patch: {candidate['name']}\n"
        f"Category: {category}\n"
        f"FP pixels: {candidate['fp']}\n"
        f"FN pixels: {candidate['fn']}\n"
        f"GT corrosion pixels: {candidate['gt_pixels']}\n"
        f"Predicted corrosion pixels: {candidate['pred_pixels']}\n"
        f"FP ratio: {candidate['fp_ratio']:.6f}\n"
        f"FN ratio: {candidate['fn_ratio']:.6f}\n"
        f"Score: {candidate['score']:.6f}\n"
        f"Threshold: {THRESHOLD}\n"
    )

    (folder / "info.txt").write_text(info, encoding="utf-8")


# --------------------------------------------------
# ПОИСК СЛОЖНЫХ ПРИМЕРОВ
# --------------------------------------------------

def mine_candidates(model):
    negatives = []
    positives = []

    image_paths = sorted(TRAIN_IMAGES.glob("*.jpg"))

    print(f"Найдено фотографий: {len(image_paths)}")
    print(f"Устройство: {DEVICE}")
    print(f"Порог: {THRESHOLD}")

    for image_index, image_path in enumerate(image_paths, start=1):
        mask_path = TRAIN_MASKS / f"{image_path.stem}.png"

        if not mask_path.exists():
            print(f"Нет маски: {mask_path}")
            continue

        image = load_image(image_path)
        mask = load_mask(mask_path)

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Размеры не совпадают: {image_path.name}"
            )

        height, width = mask.shape

        if height % PATCH_SIZE != 0 or width % PATCH_SIZE != 0:
            raise ValueError(
                f"Размер изображения не делится на {PATCH_SIZE}: "
                f"{image_path.name}"
            )

        for y in range(0, height, PATCH_SIZE):
            for x in range(0, width, PATCH_SIZE):

                image_patch = image[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ]

                gt = mask[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ]

                tensor = image_to_tensor(image_patch)

                with torch.inference_mode():
                    logits = model(tensor)
                    probability = torch.sigmoid(logits)[0, 0]
                    pred = (
                        probability >= THRESHOLD
                    ).cpu().numpy()

                fp = int(np.count_nonzero((~gt) & pred))
                fn = int(np.count_nonzero(gt & (~pred)))

                gt_pixels = int(np.count_nonzero(gt))
                background_pixels = gt.size - gt_pixels
                pred_pixels = int(np.count_nonzero(pred))

                fp_ratio = (
                    fp / background_pixels
                    if background_pixels > 0 else 0.0
                )

                fn_ratio = (
                    fn / gt_pixels
                    if gt_pixels > 0 else 0.0
                )

                common = {
                    "source": image_path.name,
                    "name": f"x{x}_y{y}",
                    "image": image_patch.copy(),
                    "gt": gt.copy(),
                    "pred": pred.copy(),
                    "fp": fp,
                    "fn": fn,
                    "gt_pixels": gt_pixels,
                    "pred_pixels": pred_pixels,
                    "fp_ratio": fp_ratio,
                    "fn_ratio": fn_ratio,
                }

                if fp >= MIN_ERROR_PIXELS:
                    negatives.append({
                        **common,
                        "score": fp_ratio,
                    })

                if fn >= MIN_ERROR_PIXELS:
                    positives.append({
                        **common,
                        "score": fn_ratio,
                    })

        print(
            f"[{image_index}/{len(image_paths)}] "
            f"Обработана {image_path.name}"
        )

    return negatives, positives


# --------------------------------------------------
# ОТБОР С ОГРАНИЧЕНИЕМ НА КОЛИЧЕСТВО ПАТЧЕЙ
# С ОДНОЙ ФОТОГРАФИИ
# --------------------------------------------------

def select_candidates(candidates, limit):
    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    selected = []
    counts = {}

    for candidate in candidates:
        source = candidate["source"]

        if counts.get(source, 0) >= MAX_PER_IMAGE:
            continue

        selected.append(candidate)
        counts[source] = counts.get(source, 0) + 1

        if len(selected) >= limit:
            break

    return selected


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Загрузка U-Net v4...")
    model = load_model()

    print("Поиск Hard Negatives и Hard Positives...")
    negatives, positives = mine_candidates(model)

    selected_negatives = select_candidates(
        negatives,
        MAX_NEGATIVES
    )

    selected_positives = select_candidates(
        positives,
        MAX_POSITIVES
    )

    print("\nСохранение Hard Negatives...")
    for rank, candidate in enumerate(
        selected_negatives, start=1
    ):
        save_candidate(candidate, "hard_negatives", rank)

    print("Сохранение Hard Positives...")
    for rank, candidate in enumerate(
        selected_positives, start=1
    ):
        save_candidate(candidate, "hard_positives", rank)

    # Общий CSV со всеми отобранными примерами.
    csv_path = OUTPUT_DIR / "manifest.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "category",
            "source",
            "patch",
            "fp",
            "fn",
            "gt_pixels",
            "pred_pixels",
            "fp_ratio",
            "fn_ratio",
            "score",
        ])

        for category, items in [
            ("hard_negative", selected_negatives),
            ("hard_positive", selected_positives),
        ]:
            for item in items:
                writer.writerow([
                    category,
                    item["source"],
                    item["name"],
                    item["fp"],
                    item["fn"],
                    item["gt_pixels"],
                    item["pred_pixels"],
                    item["fp_ratio"],
                    item["fn_ratio"],
                    item["score"],
                ])

    print("\nГОТОВО")
    print(f"Кандидатов FP: {len(negatives)}")
    print(f"Кандидатов FN: {len(positives)}")
    print(f"Отобрано Hard Negatives: {len(selected_negatives)}")
    print(f"Отобрано Hard Positives: {len(selected_positives)}")
    print(f"Результаты: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
