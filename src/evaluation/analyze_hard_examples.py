
from pathlib import Path
from collections import defaultdict
import csv
import math

from PIL import Image, ImageDraw, ImageFont


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "virginia_hard_examples"
)

NEGATIVE_CSV = INPUT_DIR / "hard_negatives.csv"
POSITIVE_CSV = INPUT_DIR / "hard_positives.csv"

NEGATIVE_IMAGES_DIR = INPUT_DIR / "hard_negatives"
POSITIVE_IMAGES_DIR = INPUT_DIR / "hard_positives"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "hard_examples_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_NEGATIVE = OUTPUT_DIR / "hard_negatives"
OUTPUT_POSITIVE = OUTPUT_DIR / "hard_positives"

OUTPUT_NEGATIVE.mkdir(exist_ok=True)
OUTPUT_POSITIVE.mkdir(exist_ok=True)

# Размеры контактных листов
THUMBNAIL_WIDTH = 320
THUMBNAIL_HEIGHT = 220

COLUMNS = 3

# Максимальное число патчей на одном контактном листе
MAX_IMAGES_PER_SHEET = 30

# Сколько исходных изображений показывать в рейтинге
TOP_ORIGINAL_IMAGES = 30


# ============================================================
# CSV HELPERS
# ============================================================

def read_csv(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def write_csv(path, rows):

    if not rows:
        print(f"Нет данных: {path.name}")
        return

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Сохранено: {path}")


def to_float(value, default=0.0):

    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def to_int(value, default=0):

    try:
        return int(float(value))
    except (ValueError, TypeError):
        return default


# ============================================================
# HARD POSITIVE CLASSIFICATION
# ============================================================

def classify_positive(row):

    recall = to_float(row.get("recall"))

    if recall <= 0.05:
        return "critical"

    elif recall <= 0.30:
        return "medium"

    else:
        return "difficult"


# ============================================================
# GROUP POSITIVES
# ============================================================

def split_hard_positives(rows):

    groups = {
        "critical": [],
        "medium": [],
        "difficult": [],
    }

    for row in rows:

        category = classify_positive(row)

        row["difficulty_group"] = category

        groups[category].append(row)

    return groups


# ============================================================
# ORIGINAL IMAGE STATISTICS
# ============================================================

def analyze_original_images(rows):

    grouped = defaultdict(list)

    for row in rows:

        original_image = row.get(
            "original_image",
            ""
        )

        if not original_image:
            original_image = "unknown"

        grouped[original_image].append(row)

    result = []

    for original_image, patches in grouped.items():

        total_fp = sum(
            to_int(row.get("fp"))
            for row in patches
        )

        total_fn = sum(
            to_int(row.get("fn"))
            for row in patches
        )

        total_tp = sum(
            to_int(row.get("tp"))
            for row in patches
        )

        recalls = [
            to_float(row.get("recall"))
            for row in patches
        ]

        gt_percentages = [
            to_float(row.get("gt_corrosion_percent"))
            for row in patches
        ]

        predicted_percentages = [
            to_float(row.get("predicted_corrosion_percent"))
            for row in patches
        ]

        result.append({

            "original_image": original_image,

            "patch_count": len(patches),

            "total_tp": total_tp,
            "total_fp": total_fp,
            "total_fn": total_fn,

            "mean_recall": sum(recalls) / len(recalls),

            "mean_gt_corrosion_percent": (
                sum(gt_percentages)
                / len(gt_percentages)
            ),

            "mean_predicted_corrosion_percent": (
                sum(predicted_percentages)
                / len(predicted_percentages)
            ),

            "zero_recall_patches": sum(
                1 for recall in recalls
                if recall == 0
            ),

        })

    result.sort(
        key=lambda row: (
            row["total_fn"],
            row["patch_count"]
        ),
        reverse=True
    )

    return result


# ============================================================
# VISUALIZATION INDEX
# ============================================================

def build_visualization_index(directory):

    index = {}

    if not directory.exists():
        return index

    for path in directory.glob("*.png"):

        # Имена файлов имеют вид:
        # 001_virginia_27_019_audit.png
        # Берём часть после первого подчёркивания.
        name = path.stem

        parts = name.split("_", 1)

        if len(parts) != 2:
            continue

        patch_name = parts[1]

        index[patch_name] = path

    return index


# ============================================================
# CONTACT SHEETS
# ============================================================

def load_font(size=16):

    candidates = [
        "arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "DejaVuSans.ttf",
    ]

    for candidate in candidates:

        try:
            return ImageFont.truetype(
                candidate,
                size
            )
        except OSError:
            continue

    return ImageFont.load_default()


def create_contact_sheet(
    rows,
    image_index,
    output_path,
    title
):

    if not rows:
        print(f"Нет изображений для: {title}")
        return

    font = load_font(15)
    title_font = load_font(22)

    chunks = [
        rows[i:i + MAX_IMAGES_PER_SHEET]
        for i in range(
            0,
            len(rows),
            MAX_IMAGES_PER_SHEET
        )
    ]

    for chunk_number, chunk in enumerate(
        chunks,
        start=1
    ):

        columns = COLUMNS

        cell_width = THUMBNAIL_WIDTH
        cell_height = THUMBNAIL_HEIGHT + 85

        chunk_rows = math.ceil(
            len(chunk) / columns
        )

        sheet = Image.new(
            "RGB",
            (
                columns * cell_width,
                60 + chunk_rows * cell_height
            ),
            "white"
        )

        draw = ImageDraw.Draw(sheet)

        draw.text(
            (15, 15),
            f"{title} | Part {chunk_number}",
            fill="black",
            font=title_font
        )

        for index, row in enumerate(chunk):

            patch_name = Path(
                str(row.get("patch", "unknown"))
            ).stem

            image_path = image_index.get(
                patch_name
            )

            x = (index % columns) * cell_width

            y = 60 + (
                index // columns
            ) * cell_height

            if image_path and image_path.exists():

                try:

                    image = Image.open(
                        image_path
                    ).convert("RGB")

                    image.thumbnail(
                        (
                            THUMBNAIL_WIDTH,
                            THUMBNAIL_HEIGHT
                        )
                    )

                    sheet.paste(
                        image,
                        (x, y)
                    )

                except Exception as error:

                    draw.text(
                        (x + 10, y + 10),
                        f"Image error: {error}",
                        fill="red",
                        font=font
                    )

            else:

                draw.text(
                    (x + 10, y + 10),
                    "Visualization not found",
                    fill="red",
                    font=font
                )

            # Информация о патче
            info_y = y + THUMBNAIL_HEIGHT + 5

            gt = to_float(
                row.get("gt_corrosion_percent")
            )

            predicted = to_float(
                row.get("predicted_corrosion_percent")
            )

            recall = to_float(
                row.get("recall")
            )

            info = (
                f"{patch_name}\n"
                f"GT: {gt:.2f}% | Pred: {predicted:.2f}%\n"
                f"Recall: {recall:.3f}"
            )

            draw.text(
                (x + 5, info_y),
                info,
                fill="black",
                font=font
            )

        output_file = output_path.parent / (
            f"{output_path.stem}_{chunk_number:02d}.jpg"
        )

        sheet.save(
            output_file,
            quality=90
        )

        print(f"Contact sheet: {output_file}")


# ============================================================
# EXPORT GROUPS
# ============================================================

def export_positive_groups(groups):

    for category, rows in groups.items():

        path = (
            OUTPUT_POSITIVE
            / f"{category}.csv"
        )

        write_csv(path, rows)


# ============================================================
# SUMMARY
# ============================================================

def create_summary(
    negative_rows,
    positive_groups,
    negative_original_stats,
    positive_original_stats
):

    result = []

    result.append({

        "category": "hard_negative",

        "patches": len(negative_rows),

        "original_images": len(
            negative_original_stats
        ),

        "mean_recall": "",

        "mean_gt_corrosion_percent": (
            sum(
                to_float(row.get("gt_corrosion_percent"))
                for row in negative_rows
            ) / max(len(negative_rows), 1)
        ),

        "total_fp": sum(
            to_int(row.get("fp"))
            for row in negative_rows
        ),

        "total_fn": sum(
            to_int(row.get("fn"))
            for row in negative_rows
        ),

    })

    for category, rows in positive_groups.items():

        result.append({

            "category": category,

            "patches": len(rows),

            "original_images": len(
                set(
                    row.get("original_image", "")
                    for row in rows
                )
            ),

            "mean_recall": (
                sum(
                    to_float(row.get("recall"))
                    for row in rows
                ) / max(len(rows), 1)
            ),

            "mean_gt_corrosion_percent": (
                sum(
                    to_float(row.get("gt_corrosion_percent"))
                    for row in rows
                ) / max(len(rows), 1)
            ),

            "total_fp": sum(
                to_int(row.get("fp"))
                for row in rows
            ),

            "total_fn": sum(
                to_int(row.get("fn"))
                for row in rows
            ),

        })

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("HARD EXAMPLES ANALYSIS")
    print("=" * 65)

    negative_rows = read_csv(
        NEGATIVE_CSV
    )

    positive_rows = read_csv(
        POSITIVE_CSV
    )

    print(
        f"Hard Negatives: {len(negative_rows)}"
    )

    print(
        f"Hard Positives: {len(positive_rows)}"
    )

    # ========================================================
    # SPLIT POSITIVES
    # ========================================================

    positive_groups = split_hard_positives(
        positive_rows
    )

    export_positive_groups(
        positive_groups
    )

    print("\nPositive groups:")

    for category, rows in positive_groups.items():

        print(
            f"{category}: {len(rows)}"
        )

    # ========================================================
    # ORIGINAL IMAGE STATISTICS
    # ========================================================

    negative_original_stats = (
        analyze_original_images(
            negative_rows
        )
    )

    positive_original_stats = (
        analyze_original_images(
            positive_rows
        )
    )

    write_csv(
        OUTPUT_DIR / "negative_by_original_image.csv",
        negative_original_stats
    )

    write_csv(
        OUTPUT_DIR / "positive_by_original_image.csv",
        positive_original_stats
    )

    # ========================================================
    # TOP ORIGINAL IMAGES
    # ========================================================

    write_csv(
        OUTPUT_DIR / "top_problematic_negative_images.csv",
        negative_original_stats[
            :TOP_ORIGINAL_IMAGES
        ]
    )

    write_csv(
        OUTPUT_DIR / "top_problematic_positive_images.csv",
        positive_original_stats[
            :TOP_ORIGINAL_IMAGES
        ]
    )

    # ========================================================
    # VISUALIZATION INDEX
    # ========================================================

    negative_index = build_visualization_index(
        NEGATIVE_IMAGES_DIR
    )

    positive_index = build_visualization_index(
        POSITIVE_IMAGES_DIR
    )

    # ========================================================
    # CONTACT SHEETS
    # ========================================================

    print("\nСоздание контактных листов...")

    create_contact_sheet(
        negative_rows,
        negative_index,
        OUTPUT_NEGATIVE / "hard_negatives",
        "HARD NEGATIVES"
    )

    for category, rows in positive_groups.items():

        create_contact_sheet(
            rows,
            positive_index,
            OUTPUT_POSITIVE / category,
            f"HARD POSITIVES: {category.upper()}"
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = create_summary(
        negative_rows,
        positive_groups,
        negative_original_stats,
        positive_original_stats
    )

    write_csv(
        OUTPUT_DIR / "summary.csv",
        summary
    )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n" + "=" * 65)
    print("FINAL REPORT")
    print("=" * 65)

    print(
        f"Hard Negatives: {len(negative_rows)}"
    )

    for category, rows in positive_groups.items():

        print(
            f"Hard Positives [{category}]: {len(rows)}"
        )

    print(
        "\nКоличество проблемных исходных изображений:"
    )

    print(
        f"Negative: {len(negative_original_stats)}"
    )

    print(
        f"Positive: {len(positive_original_stats)}"
    )

    print("\nТоп-10 проблемных исходных изображений:")

    for row in positive_original_stats[:10]:

        print(
            f"{row['original_image']} | "
            f"Patches={row['patch_count']} | "
            f"FN={row['total_fn']} | "
            f"Recall={row['mean_recall']:.4f}"
        )

    print("\nРезультаты сохранены:")
    print(OUTPUT_DIR)

    print("\nАнализ завершён.")


if __name__ == "__main__":
    main()
