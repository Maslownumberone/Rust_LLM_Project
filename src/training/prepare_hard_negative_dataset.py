
from pathlib import Path
from PIL import Image
import csv
import re
import shutil


# ============================================================
# НАСТРОЙКИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_DIR = PROJECT_ROOT / "results" / "hard_negatives"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "hard_negatives_v1"
)

IMAGES_DIR = OUTPUT_DIR / "images"
MASKS_DIR = OUTPUT_DIR / "masks"

# Максимальное количество патчей в итоговой выборке
MAX_PATCHES = 15

# Максимальное количество патчей с одной фотографии
MAX_PER_SOURCE_IMAGE = 3

EXPECTED_SIZE = (512, 512)


# ============================================================
# ЧТЕНИЕ ИНФОРМАЦИИ О ПАТЧЕ
# ============================================================

def read_patch_info(folder):
    info_path = folder / "info.txt"

    if not info_path.exists():
        raise FileNotFoundError(
            f"Не найден файл информации: {info_path}"
        )

    text = info_path.read_text(encoding="utf-8")

    source_match = re.search(
        r"Source image:\s*(.+)",
        text
    )

    coordinates_match = re.search(
        r"Coordinates:\s*x=(\d+),\s*y=(\d+)",
        text
    )

    ratio_match = re.search(
        r"False positive ratio:\s*([\d.]+)",
        text
    )

    if not source_match or not coordinates_match:
        raise ValueError(
            f"Не удалось прочитать информацию: {info_path}"
        )

    source_image = source_match.group(1).strip()

    x = int(coordinates_match.group(1))
    y = int(coordinates_match.group(2))

    fp_ratio = (
        float(ratio_match.group(1))
        if ratio_match
        else None
    )

    return {
        "source_image": source_image,
        "x": x,
        "y": y,
        "fp_ratio": fp_ratio,
    }


# ============================================================
# ПРОВЕРКА ИЗОБРАЖЕНИЯ И МАСКИ
# ============================================================

def validate_patch(image_path, mask_path):
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    with Image.open(image_path) as image:
        if image.size != EXPECTED_SIZE:
            raise ValueError(
                f"Неверный размер изображения: "
                f"{image_path}, {image.size}"
            )

        if image.mode != "RGB":
            raise ValueError(
                f"Изображение должно быть RGB: {image_path}"
            )

    with Image.open(mask_path) as mask:
        if mask.size != EXPECTED_SIZE:
            raise ValueError(
                f"Неверный размер маски: "
                f"{mask_path}, {mask.size}"
            )

        mask = mask.convert("L")

        values = set(mask.getdata())

        if not values.issubset({0, 255}):
            raise ValueError(
                f"Маска не является бинарной: {mask_path}. "
                f"Найденные значения: {values}"
            )


# ============================================================
# ПОИСК КАНДИДАТОВ
# ============================================================

def collect_candidates():
    if not SOURCE_DIR.exists():
        raise FileNotFoundError(
            f"Не найдена папка с результатами Hard Negative Mining: "
            f"{SOURCE_DIR}"
        )

    folders = sorted(
        SOURCE_DIR.glob("rank_*"),
        key=lambda path: int(
            path.name.replace("rank_", "")
        )
    )

    candidates = []

    for folder in folders:
        info = read_patch_info(folder)

        image_path = folder / "image.png"
        mask_path = folder / "ground_truth.png"

        validate_patch(image_path, mask_path)

        candidates.append({
            **info,
            "rank": int(folder.name.replace("rank_", "")),
            "folder": folder,
            "image_path": image_path,
            "mask_path": mask_path,
        })

    return candidates


# ============================================================
# ОТБОР ПАТЧЕЙ
# ============================================================

def select_candidates(candidates):
    selected = []
    source_counts = {}

    for item in candidates:
        source_image = item["source_image"]

        current_count = source_counts.get(
            source_image,
            0
        )

        if current_count >= MAX_PER_SOURCE_IMAGE:
            continue

        selected.append(item)

        source_counts[source_image] = current_count + 1

        if len(selected) >= MAX_PATCHES:
            break

    return selected


# ============================================================
# ПОДГОТОВКА ВЫХОДНЫХ ПАПОК
# ============================================================

def prepare_output_directories():
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Папка уже существует: {OUTPUT_DIR}\n"
            "Чтобы не смешивать результаты разных запусков, "
            "переименуйте или удалите её перед повторным запуском."
        )

    IMAGES_DIR.mkdir(parents=True)
    MASKS_DIR.mkdir(parents=True)


# ============================================================
# КОПИРОВАНИЕ ПАТЧЕЙ
# ============================================================

def save_selected_patches(selected):
    manifest_path = OUTPUT_DIR / "manifest.csv"

    rows = []

    for index, item in enumerate(selected, start=1):
        patch_name = f"hn_{index:03d}.png"

        image_destination = IMAGES_DIR / patch_name
        mask_destination = MASKS_DIR / patch_name

        shutil.copy2(
            item["image_path"],
            image_destination
        )

        shutil.copy2(
            item["mask_path"],
            mask_destination
        )

        rows.append({
            "patch": patch_name,
            "source_image": item["source_image"],
            "source_x": item["x"],
            "source_y": item["y"],
            "original_rank": item["rank"],
            "false_positive_ratio": item["fp_ratio"],
        })

        print(
            f"{index:02d}/{len(selected)} "
            f"{patch_name} <- {item['source_image']} "
            f"| rank={item['rank']}"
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
                "patch",
                "source_image",
                "source_x",
                "source_y",
                "original_rank",
                "false_positive_ratio",
            ]
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# ОСНОВНАЯ ПРОГРАММА
# ============================================================

def main():
    print("=" * 65)
    print("ПОДГОТОВКА HARD NEGATIVE DATASET")
    print("=" * 65)

    print(f"Источник: {SOURCE_DIR}")
    print(f"Результат: {OUTPUT_DIR}")
    print(f"Максимум патчей: {MAX_PATCHES}")
    print(
        "Максимум с одной фотографии: "
        f"{MAX_PER_SOURCE_IMAGE}"
    )

    candidates = collect_candidates()

    print(
        f"\nНайдено исходных патчей: {len(candidates)}"
    )

    selected = select_candidates(candidates)

    if not selected:
        raise RuntimeError(
            "Не удалось отобрать ни одного патча."
        )

    prepare_output_directories()

    save_selected_patches(selected)

    unique_sources = {
        item["source_image"]
        for item in selected
    }

    print("\n" + "=" * 65)
    print("ПОДГОТОВКА ЗАВЕРШЕНА")
    print("=" * 65)

    print(f"Всего патчей: {len(selected)}")
    print(f"Исходных фотографий: {len(unique_sources)}")
    print(f"Изображения: {IMAGES_DIR}")
    print(f"Маски: {MASKS_DIR}")
    print(f"Манифест: {OUTPUT_DIR / 'manifest.csv'}")


if __name__ == "__main__":
    main()
