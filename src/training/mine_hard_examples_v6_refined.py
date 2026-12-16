from pathlib import Path
import csv
import shutil

import numpy as np
from PIL import Image

import torch
from src.models.unet import UNet


# ==================================================
# НАСТРОЙКИ
# ==================================================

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

# Отдельная папка, чтобы не перезаписать результаты предыдущего запуска v6.
OUTPUT_DIR = PROJECT_ROOT / "results/hard_examples_v6_refined"

PATCH_SIZE = 512
THRESHOLD = 0.8

MAX_NEGATIVES = 30
MAX_POSITIVES = 30
MAX_MIXED = 20
MAX_PER_IMAGE = 3

# Минимальные абсолютные количества ошибочных пикселей.
MIN_FP_PIXELS = 5_000
MIN_FN_PIXELS = 2_000

# Hard Positive должен содержать достаточно настоящей коррозии.
MIN_GT_CORROSION_RATIO = 0.05

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==================================================
# ЗАГРУЗКА МОДЕЛИ
# ==================================================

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


# ==================================================
# ЧТЕНИЕ ДАННЫХ
# ==================================================

def load_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def load_mask(path):
    with Image.open(path) as mask_image:
        mask = np.asarray(mask_image.convert("RGB"), dtype=np.uint8)

    # В исходной разметке коррозия отмечена зелёным цветом,
    # фон — чёрным.
    return mask[:, :, 1] > 0


def image_to_tensor(image):
    array = image.astype(np.float32) / 255.0
    tensor = torch.from_numpy(array)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)
    return tensor.to(DEVICE)


# ==================================================
# МЕТРИКИ ПАТЧА
# ==================================================

def calculate_metrics(gt, pred):
    tp = int(np.count_nonzero(gt & pred))
    fp = int(np.count_nonzero((~gt) & pred))
    fn = int(np.count_nonzero(gt & (~pred)))
    tn = int(np.count_nonzero((~gt) & (~pred)))

    total = int(gt.size)
    gt_pixels = tp + fn
    pred_pixels = tp + fp
    background_pixels = fp + tn

    gt_ratio = gt_pixels / total
    pred_ratio = pred_pixels / total
    fp_ratio = fp / background_pixels if background_pixels else 0.0
    fn_ratio = fn / gt_pixels if gt_pixels else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "gt_pixels": gt_pixels,
        "pred_pixels": pred_pixels,
        "background_pixels": background_pixels,
        "gt_ratio": gt_ratio,
        "pred_ratio": pred_ratio,
        "fp_ratio": fp_ratio,
        "fn_ratio": fn_ratio,
    }


def classify_candidate(metrics):
    """Возвращает одну категорию, чтобы патч не дублировался."""
    fp_hard = metrics["fp"] >= MIN_FP_PIXELS
    fn_hard = (
        metrics["fn"] >= MIN_FN_PIXELS
        and metrics["gt_ratio"] >= MIN_GT_CORROSION_RATIO
    )

    if fp_hard and fn_hard:
        return "mixed"
    if fp_hard:
        return "hard_negatives"
    if fn_hard:
        return "hard_positives"
    return None


def candidate_score(category, metrics):
    """
    Ранжирование учитывает и долю ошибки, и её абсолютный размер.
    Для смешанных патчей объединяются FP- и FN-составляющие.
    """
    fp_component = metrics["fp_ratio"] * np.sqrt(metrics["fp"])
    fn_component = metrics["fn_ratio"] * np.sqrt(metrics["fn"])

    if category == "hard_negatives":
        return float(fp_component)
    if category == "hard_positives":
        return float(fn_component)
    return float(fp_component + fn_component)


# ==================================================
# СОХРАНЕНИЕ ВИЗУАЛИЗАЦИЙ
# ==================================================

def save_candidate(candidate, rank):
    category = candidate["category"]
    folder = (
        OUTPUT_DIR
        / category
        / f"rank_{rank:02d}_{candidate['source']}_{candidate['patch']}"
    )
    folder.mkdir(parents=True, exist_ok=True)

    image = candidate["image"]
    gt = candidate["gt"]
    pred = candidate["pred"]
    probability = candidate["probability"]

    Image.fromarray(image).save(folder / "image.png")
    Image.fromarray(gt.astype(np.uint8) * 255).save(
        folder / "ground_truth.png"
    )
    Image.fromarray(pred.astype(np.uint8) * 255).save(
        folder / "prediction.png"
    )
    probability_image = np.clip(probability * 255, 0, 255).astype(np.uint8)
    Image.fromarray(probability_image).save(folder / "probability.png")

    tp = gt & pred
    fp = (~gt) & pred
    fn = gt & (~pred)

    # Цвета: TP — зелёный, FP — красный, FN — синий, TN — чёрный.
    errors = np.zeros((*gt.shape, 3), dtype=np.uint8)
    errors[tp] = [0, 255, 0]
    errors[fp] = [255, 0, 0]
    errors[fn] = [0, 0, 255]
    Image.fromarray(errors).save(folder / "errors.png")

    overlay = image.astype(np.float32).copy()
    colors = np.zeros_like(overlay)
    colors[tp] = [0, 255, 0]
    colors[fp] = [255, 0, 0]
    colors[fn] = [0, 0, 255]

    active = tp | fp | fn
    overlay[active] = (
        0.55 * overlay[active] + 0.45 * colors[active]
    )
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(
        folder / "overlay.png"
    )

    m = candidate["metrics"]
    info = (
        f"Source image: {candidate['source']}\n"
        f"Patch: {candidate['patch']}\n"
        f"Coordinates: x={candidate['x']}, y={candidate['y']}\n"
        f"Category: {category}\n"
        f"TP pixels: {m['tp']}\n"
        f"FP pixels: {m['fp']}\n"
        f"FN pixels: {m['fn']}\n"
        f"TN pixels: {m['tn']}\n"
        f"GT corrosion pixels: {m['gt_pixels']}\n"
        f"Predicted corrosion pixels: {m['pred_pixels']}\n"
        f"GT corrosion ratio: {m['gt_ratio']:.6f}\n"
        f"Predicted corrosion ratio: {m['pred_ratio']:.6f}\n"
        f"FP ratio: {m['fp_ratio']:.6f}\n"
        f"FN ratio: {m['fn_ratio']:.6f}\n"
        f"Score: {candidate['score']:.6f}\n"
        f"Threshold: {THRESHOLD}\n"
    )
    (folder / "info.txt").write_text(info, encoding="utf-8")


# ==================================================
# ПОИСК КАНДИДАТОВ
# ==================================================

def mine_candidates(model):
    candidates = {
        "hard_negatives": [],
        "hard_positives": [],
        "mixed": [],
    }

    image_paths = sorted(TRAIN_IMAGES.glob("*.jpg"))

    if not image_paths:
        raise FileNotFoundError(
            f"В папке не найдены JPG-изображения: {TRAIN_IMAGES}"
        )

    print(f"Найдено обучающих фотографий: {len(image_paths)}")
    print(f"Устройство: {DEVICE}")
    print(f"Порог предсказания: {THRESHOLD}")

    for image_index, image_path in enumerate(image_paths, start=1):
        mask_path = TRAIN_MASKS / f"{image_path.stem}.png"

        if not mask_path.exists():
            print(f"[ПРОПУСК] Нет маски: {mask_path}")
            continue

        image = load_image(image_path)
        mask = load_mask(mask_path)

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Размеры изображения и маски не совпадают: {image_path.name}"
            )

        height, width = mask.shape
        if height % PATCH_SIZE != 0 or width % PATCH_SIZE != 0:
            raise ValueError(
                f"Размер изображения {image_path.name} "
                f"не делится на PATCH_SIZE={PATCH_SIZE}"
            )

        for y in range(0, height, PATCH_SIZE):
            for x in range(0, width, PATCH_SIZE):
                image_patch = image[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
                gt = mask[y:y + PATCH_SIZE, x:x + PATCH_SIZE]

                tensor = image_to_tensor(image_patch)

                with torch.inference_mode():
                    logits = model(tensor)
                    probability = torch.sigmoid(logits)[0, 0].cpu().numpy()

                pred = probability >= THRESHOLD
                metrics = calculate_metrics(gt, pred)
                category = classify_candidate(metrics)

                if category is None:
                    continue

                score = candidate_score(category, metrics)

                candidates[category].append({
                    "source": image_path.name,
                    "patch": f"x{x}_y{y}",
                    "x": x,
                    "y": y,
                    "category": category,
                    "image": image_patch.copy(),
                    "gt": gt.copy(),
                    "pred": pred.copy(),
                    "probability": probability.copy(),
                    "metrics": metrics,
                    "score": score,
                    "reason": (
                        "FP и FN выше порогов"
                        if category == "mixed"
                        else "FP выше порога"
                        if category == "hard_negatives"
                        else "FN выше порога и GT corrosion >= 5%"
                    ),
                })

        print(
            f"[{image_index}/{len(image_paths)}] "
            f"Обработана {image_path.name}"
        )

    return candidates


# ==================================================
# ОТБОР С ОГРАНИЧЕНИЕМ НА ФОТОГРАФИЮ
# ==================================================

def select_candidates(items, limit):
    items = sorted(items, key=lambda item: item["score"], reverse=True)

    selected = []
    counts_by_source = {}

    for candidate in items:
        source = candidate["source"]

        if counts_by_source.get(source, 0) >= MAX_PER_IMAGE:
            continue

        selected.append(candidate)
        counts_by_source[source] = counts_by_source.get(source, 0) + 1

        if len(selected) >= limit:
            break

    return selected


# ==================================================
# MANIFEST CSV
# ==================================================

def save_manifest(selected_by_category):
    csv_path = OUTPUT_DIR / "manifest.csv"

    fieldnames = [
        "category", "source", "patch", "x", "y", "reason",
        "tp", "fp", "fn", "tn",
        "gt_pixels", "pred_pixels", "background_pixels",
        "gt_ratio", "pred_ratio", "fp_ratio", "fn_ratio",
        "score", "threshold",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for category, items in selected_by_category.items():
            for item in items:
                m = item["metrics"]
                writer.writerow({
                    "category": category,
                    "source": item["source"],
                    "patch": item["patch"],
                    "x": item["x"],
                    "y": item["y"],
                    "reason": item["reason"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "tn": m["tn"],
                    "gt_pixels": m["gt_pixels"],
                    "pred_pixels": m["pred_pixels"],
                    "background_pixels": m["background_pixels"],
                    "gt_ratio": m["gt_ratio"],
                    "pred_ratio": m["pred_ratio"],
                    "fp_ratio": m["fp_ratio"],
                    "fn_ratio": m["fn_ratio"],
                    "score": item["score"],
                    "threshold": THRESHOLD,
                })

    return csv_path


# ==================================================
# MAIN
# ==================================================

def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Не найден checkpoint: {CHECKPOINT}")
    if not TRAIN_IMAGES.exists():
        raise FileNotFoundError(f"Не найдена папка изображений: {TRAIN_IMAGES}")
    if not TRAIN_MASKS.exists():
        raise FileNotFoundError(f"Не найдена папка масок: {TRAIN_MASKS}")

    # Удаляем только новую папку refined-результатов, не старую hard_examples_v6.
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Загрузка U-Net v4...")
    model = load_model()

    print("\nПоиск сложных патчей только в train...")
    candidates = mine_candidates(model)

    limits = {
        "hard_negatives": MAX_NEGATIVES,
        "hard_positives": MAX_POSITIVES,
        "mixed": MAX_MIXED,
    }

    selected_by_category = {}
    for category, limit in limits.items():
        selected_by_category[category] = select_candidates(
            candidates[category],
            limit
        )

    for category, items in selected_by_category.items():
        print(f"\nСохранение {category}: {len(items)}")
        for rank, candidate in enumerate(items, start=1):
            save_candidate(candidate, rank)

    csv_path = save_manifest(selected_by_category)

    print("\n========== ИТОГ ==========")
    for category in limits:
        print(
            f"{category}: кандидатов={len(candidates[category])}, "
            f"отобрано={len(selected_by_category[category])}"
        )

    total_selected = sum(len(items) for items in selected_by_category.values())
    print(f"Всего отобрано патчей: {total_selected}")
    print(f"Manifest: {csv_path}")
    print(f"Результаты: {OUTPUT_DIR}")
    print("\nПроверка: использовалась только обучающая выборка train.")


if __name__ == "__main__":
    main()
