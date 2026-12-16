
from pathlib import Path
import random
import csv

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from PIL import Image


# ============================================================
# НАСТРОЙКИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Corrosion Condition State Classification"
    / "original"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "virginia_annotation_audit"
)

SPLIT = "Train"

SAMPLE_COUNT = 20
RANDOM_SEED = 42


# Цвета исходной палитры масок
CLASS_COLORS = [
    (0, 0, 0),          # 0 - Background
    (128, 0, 0),        # 1 - Fair
    (0, 128, 0),        # 2 - Poor
    (128, 128, 0),      # 3 - Severe
]

CLASS_NAMES = {
    0: "Background",
    1: "Fair corrosion",
    2: "Poor corrosion",
    3: "Severe corrosion",
}


# ============================================================
# ЗАГРУЗКА ДАННЫХ
# ============================================================

def load_sample(image_path, mask_path):

    with Image.open(image_path) as img:
        image = np.asarray(img.convert("RGB"))

    with Image.open(mask_path) as img:
        mask = np.asarray(img)

    if mask.ndim != 2:
        raise ValueError(
            f"Маска должна быть одноканальной: {mask_path}"
        )

    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Размеры изображения и маски не совпадают: "
            f"{image_path.name}"
        )

    unique_values = set(np.unique(mask).tolist())

    unexpected = unique_values - {0, 1, 2, 3}

    if unexpected:
        raise ValueError(
            f"Неизвестные значения маски {mask_path.name}: "
            f"{unexpected}"
        )

    return image, mask


# ============================================================
# ВЫБОР СЛУЧАЙНЫХ ИЗОБРАЖЕНИЙ
# ============================================================

def select_samples():

    split_dir = DATASET_ROOT / SPLIT

    images_dir = split_dir / "images"
    masks_dir = split_dir / "masks"

    image_files = sorted(
        images_dir.glob("*.jpeg"),
        key=lambda p: int(p.stem)
    )

    samples = []

    for image_path in image_files:

        mask_path = masks_dir / f"{image_path.stem}.png"

        if not mask_path.exists():
            print(f"Нет маски: {image_path.name}")
            continue

        samples.append((image_path, mask_path))

    if len(samples) < SAMPLE_COUNT:
        raise RuntimeError(
            f"Найдено только {len(samples)} пар, "
            f"нужно минимум {SAMPLE_COUNT}"
        )

    rng = random.Random(RANDOM_SEED)

    selected = rng.sample(samples, SAMPLE_COUNT)

    return sorted(
        selected,
        key=lambda pair: int(pair[0].stem)
    )


# ============================================================
# АНАЛИЗ ПЛОЩАДИ МАСОК
# ============================================================

def calculate_statistics(mask):

    total_pixels = mask.size

    stats = {}

    for class_id, class_name in CLASS_NAMES.items():

        pixels = int(np.count_nonzero(mask == class_id))

        stats[f"{class_name}_pixels"] = pixels

        stats[f"{class_name}_percent"] = (
            pixels / total_pixels * 100
        )

    corrosion_pixels = int(np.count_nonzero(mask > 0))

    stats["corrosion_pixels"] = corrosion_pixels

    stats["corrosion_percent"] = (
        corrosion_pixels / total_pixels * 100
    )

    stats["total_pixels"] = total_pixels

    return stats


# ============================================================
# ВИЗУАЛИЗАЦИЯ
# ============================================================

def create_visualization(image, mask, image_name):

    binary_mask = (mask > 0).astype(np.uint8)

    # Цветовая карта четырёх исходных классов
    colors = [
        tuple(channel / 255 for channel in color)
        for color in CLASS_COLORS
    ]

    class_cmap = ListedColormap(colors)

    class_norm = BoundaryNorm(
        [-0.5, 0.5, 1.5, 2.5, 3.5],
        class_cmap.N
    )

    fig, axes = plt.subplots(
        1, 4,
        figsize=(22, 7)
    )

    # 1. Оригинал
    axes[0].imshow(image)
    axes[0].set_title("Original")

    # 2. Исходная маска
    axes[1].imshow(
        mask,
        cmap=class_cmap,
        norm=class_norm,
        interpolation="nearest"
    )
    axes[1].set_title("Original mask: 0-3")

    # 3. Бинарная маска
    axes[2].imshow(
        binary_mask,
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )
    axes[2].set_title("Binary mask")

    # 4. Наложение
    axes[3].imshow(image)

    axes[3].imshow(
        binary_mask,
        cmap="Reds",
        alpha=0.4,
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    axes[3].set_title("Overlay")

    for ax in axes:
        ax.axis("off")

    corrosion_percent = (
        np.count_nonzero(binary_mask)
        / binary_mask.size
        * 100
    )

    fig.suptitle(
        f"{SPLIT} / {image_name} | "
        f"Corrosion: {corrosion_percent:.2f}%",
        fontsize=16
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / f"{image_name}.png"

    fig.savefig(
        output_path,
        dpi=130,
        bbox_inches="tight"
    )

    plt.close(fig)

    return output_path


# ============================================================
# СОХРАНЕНИЕ CSV
# ============================================================

def save_statistics(rows):

    csv_path = OUTPUT_DIR / "audit_statistics.csv"

    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV сохранён: {csv_path}")


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("VIRGINIA TECH ANNOTATION AUDIT")
    print("=" * 60)

    print(f"Раздел: {SPLIT}")
    print(f"Количество изображений: {SAMPLE_COUNT}")
    print(f"Random seed: {RANDOM_SEED}")

    samples = select_samples()

    statistics_rows = []

    for number, (image_path, mask_path) in enumerate(
        samples,
        start=1
    ):

        image, mask = load_sample(
            image_path,
            mask_path
        )

        stats = calculate_statistics(mask)

        output_path = create_visualization(
            image,
            mask,
            image_path.stem
        )

        row = {
            "image": image_path.name,
            "width": image.shape[1],
            "height": image.shape[0],
            **stats
        }

        statistics_rows.append(row)

        print(
            f"[{number:02d}/{SAMPLE_COUNT}] "
            f"{image_path.name} | "
            f"Коррозия: "
            f"{stats['corrosion_percent']:.2f}%"
        )

    save_statistics(statistics_rows)

    print("\n" + "=" * 60)
    print("АУДИТ ПОДГОТОВЛЕН")
    print("=" * 60)

    print(f"Изображения: {OUTPUT_DIR}")
    print(f"Всего проверено: {len(samples)}")


if __name__ == "__main__":
    main()
