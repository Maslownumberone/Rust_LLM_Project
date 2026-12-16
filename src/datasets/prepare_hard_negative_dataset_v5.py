
from pathlib import Path
import csv
import re
import shutil

from PIL import Image


# ============================================================
# НАСТРОЙКИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = (
    PROJECT_ROOT / "results" / "hard_negatives_v4"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "processed"
    / "hard_negatives_v5"
)

MAX_PATCHES = 30
MAX_PER_IMAGE = 3

PATCH_SIZE = 512


# ============================================================
# ПОЛУЧЕНИЕ ИНФОРМАЦИИ О ПАТЧЕ
# ============================================================

def parse_info(info_path):
    text = info_path.read_text(encoding="utf-8")

    source_match = re.search(
        r"Source image:\s*(.+)",
        text
    )

    coordinates_match = re.search(
        r"Coordinates:\s*x=(\d+),\s*y=(\d+)",
        text
    )

    fp_match = re.search(
        r"False positive ratio:\s*([\d.]+)",
        text
    )

    if not all([
        source_match,
        coordinates_match,
        fp_match
    ]):
        raise ValueError(
            f"Не удалось прочитать информацию: {info_path}"
        )

    return {
        "source_image": source_match.group(1).strip(),
        "x": int(coordinates_match.group(1)),
        "y": int(coordinates_match.group(2)),
        "fp_ratio": float(fp_match.group(1))
    }


# ============================================================
# ПРОВЕРКА ИЗОБРАЖЕНИЙ
# ============================================================

def validate_patch(folder):
    image_path = folder / "image.png"
    mask_path = folder / "ground_truth.png"
    info_path = folder / "info.txt"

    for path in [image_path, mask_path, info_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Отсутствует файл: {path}"
            )

    with Image.open(image_path) as image:
        image = image.convert("RGB")

        if image.size != (PATCH_SIZE, PATCH_SIZE):
            raise ValueError(
                f"Неверный размер изображения: "
                f"{folder.name}, {image.size}"
            )

    with Image.open(mask_path) as mask:
        mask = mask.convert("L")

        if mask.size != (PATCH_SIZE, PATCH_SIZE):
            raise ValueError(
                f"Неверный размер маски: "
                f"{folder.name}, {mask.size}"
            )

        values = set(mask.getdata())

        if not values.issubset({0, 255}):
            raise ValueError(
                f"Маска содержит неожиданные значения: "
                f"{folder.name}, {values}"
            )

    return parse_info(info_path)


# ============================================================
# ПОИСК ИСХОДНЫХ ПАТЧЕЙ
# ============================================================

def find_candidates():
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Не найдена папка: {SOURCE_DIR}"
        )

    folders = sorted(
        SOURCE_DIR.glob("rank_*"),
        key=lambda path: int(
            path.name.replace("rank_", "")
        )
    )

    candidates = []

    for folder in folders:
        info = validate_patch(folder)

        candidates.append({
            "folder": folder,
            "rank": int(folder.name.replace("rank_", "")),
            **info
        })

    return candidates


# ============================================================
# ОТБОР ПАТЧЕЙ
# ============================================================

def select_candidates(candidates):
    selected = []
    image_counts = {}

    for item in candidates:
        source_image = item["source_image"]

        current_count = image_counts.get(
            source_image, 0
        )

        if current_count >= MAX_PER_IMAGE:
            continue

        selected.append(item)

        image_counts[source_image] = current_count + 1

        if len(selected) >= MAX_PATCHES:
            break

    return selected


# ============================================================
# СОХРАНЕНИЕ ДАТАСЕТА
# ============================================================

def save_dataset(selected):
    images_dir = OUTPUT_DIR / "images"
    masks_dir = OUTPUT_DIR / "masks"

    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = OUTPUT_DIR / "manifest.csv"

    rows = []

    for index, item in enumerate(selected, start=1):
        patch_name = f"hn_{index:03d}.png"

        source_folder = item["folder"]

        source_image = source_folder / "image.png"
        source_mask = source_folder / "ground_truth.png"

        destination_image = images_dir / patch_name
        destination_mask = masks_dir / patch_name

        shutil.copy2(
            source_image,
            destination_image
        )

        shutil.copy2(
            source_mask,
            destination_mask
        )

        rows.append({
            "patch_name": patch_name,
            "source_image": item["source_image"],
            "source_rank": item["rank"],
            "x": item["x"],
            "y": item["y"],
            "fp_ratio": item["fp_ratio"]
        })

        print(
            f"{index:02d}. {patch_name} "
            f"<- {item['source_image']} "
            f"| FP ratio: {item['fp_ratio']:.4f}"
        )

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "patch_name",
                "source_image",
                "source_rank",
                "x",
                "y",
                "fp_ratio"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    return images_dir, masks_dir, manifest_path


# ============================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():
    print("=" * 60)
    print("ПОДГОТОВКА HARD NEGATIVES V5")
    print("=" * 60)

    print(f"Источник: {SOURCE_DIR}")
    print(f"Результат: {OUTPUT_DIR}")

    candidates = find_candidates()

    print(
        f"\nНайдено исходных патчей: "
        f"{len(candidates)}"
    )

    selected = select_candidates(candidates)

    if not selected:
        raise RuntimeError(
            "Не удалось отобрать патчи"
        )

    print(
        f"Отобрано патчей: {len(selected)}"
    )

    print("\nСОХРАНЕНИЕ ПАТЧЕЙ")
    print("-" * 60)

    images_dir, masks_dir, manifest_path = (
        save_dataset(selected)
    )

    print("\nПОДГОТОВКА ЗАВЕРШЕНА")
    print("-" * 60)

    print(f"Изображений: {len(selected)}")
    print(f"Масок: {len(selected)}")
    print(f"Изображения: {images_dir}")
    print(f"Маски: {masks_dir}")
    print(f"Manifest: {manifest_path}")

    print("\nКоличество патчей по фотографиям:")

    counts = {}

    for item in selected:
        name = item["source_image"]
        counts[name] = counts.get(name, 0) + 1

    for name, count in sorted(counts.items()):
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()
