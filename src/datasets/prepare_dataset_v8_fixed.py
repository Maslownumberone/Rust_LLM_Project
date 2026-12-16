from pathlib import Path
import csv

import numpy as np
from PIL import Image


# ============================================================
# ПУТИ И НАСТРОЙКИ
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OSTRAVA_ROOT = (
    PROJECT_ROOT / "data" / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
)

VIRGINIA_ROOT = (
    PROJECT_ROOT / "data" / "raw"
    / "Corrosion Condition State Classification"
)

OUTPUT_ROOT = PROJECT_ROOT / "data" / "processed_v8"

PATCH_SIZE = 512

EXCLUDED_OSTRAVA_TRAIN = {"73", "74", "75"}
EXCLUDED_VIRGINIA_TRAIN = {"233"}


# ============================================================
# ЧТЕНИЕ ИЗОБРАЖЕНИЙ И МАСОК
# ============================================================

def load_image(path):
    with Image.open(path) as source:
        return np.asarray(source.convert("RGB"), dtype=np.uint8)


def load_ostrava_mask(path):
    """Зелёный RGB (61, 245, 61) — коррозия; чёрный — фон."""
    with Image.open(path) as source:
        mask = np.asarray(source.convert("RGB"), dtype=np.uint8)

    corrosion = np.all(
        mask == np.array([61, 245, 61]),
        axis=2
    )
    return corrosion.astype(np.uint8)


def load_virginia_mask(path):
    """
    0 — Background / Good
    1 — Fair corrosion
    2 — Poor corrosion
    3 — Severe corrosion

    Все степени коррозии объединяются в один бинарный класс.
    """
    with Image.open(path) as source:
        mask = np.asarray(source)

    unique_values = set(np.unique(mask).tolist())
    unexpected = unique_values - {0, 1, 2, 3}
    if unexpected:
        raise ValueError(
            f"Неизвестные значения маски {path}: {unexpected}"
        )

    return (mask > 0).astype(np.uint8)


# ============================================================
# ИЗВЛЕЧЕНИЕ ПАТЧЕЙ
# ============================================================

def get_positions(length):
    return range(0, length, PATCH_SIZE)


def extract_patch(array, y, x, is_mask=False):
    """
    Возвращает патч 512x512.

    Для изображения используем edge padding: крайние пиксели
    повторяются до размера 512x512. Это существенно надёжнее и
    быстрее reflect padding на очень узких остатках изображения.

    Для маски дополнение нулём означает отсутствие размеченной
    коррозии за пределами исходной фотографии.
    """
    height, width = array.shape[:2]

    patch = array[
        y:min(y + PATCH_SIZE, height),
        x:min(x + PATCH_SIZE, width)
    ]

    pad_bottom = PATCH_SIZE - patch.shape[0]
    pad_right = PATCH_SIZE - patch.shape[1]

    if pad_bottom > 0 or pad_right > 0:
        if is_mask:
            patch = np.pad(
                patch,
                ((0, pad_bottom), (0, pad_right)),
                mode="constant",
                constant_values=0
            )
        else:
            patch = np.pad(
                patch,
                ((0, pad_bottom), (0, pad_right), (0, 0)),
                mode="edge"
            )

    return patch


# ============================================================
# СОХРАНЕНИЕ ПАТЧЕЙ С ВОЗОБНОВЛЕНИЕМ
# ============================================================

manifest_rows = []


def save_image_patches(image, mask, source, split, image_name):
    if image.shape[:2] != mask.shape:
        raise ValueError(
            f"Размеры изображения и маски не совпадают: {image_name}. "
            f"Изображение: {image.shape[:2]}, маска: {mask.shape}"
        )

    height, width = mask.shape

    image_output = OUTPUT_ROOT / split / "images"
    mask_output = OUTPUT_ROOT / split / "masks"
    image_output.mkdir(parents=True, exist_ok=True)
    mask_output.mkdir(parents=True, exist_ok=True)

    positions_y = list(get_positions(height))
    positions_x = list(get_positions(width))
    total_for_image = len(positions_y) * len(positions_x)

    patch_number = 0
    saved_now = 0
    skipped_existing = 0

    for y in positions_y:
        for x in positions_x:
            patch_number += 1

            patch_name = f"{source}_{image_name}_{patch_number:03d}.png"
            image_path = image_output / patch_name
            mask_path = mask_output / patch_name

            # Считаем и записываем строку manifest даже для патча,
            # который уже был создан предыдущим запуском.
            mask_patch = extract_patch(mask, y, x, is_mask=True)
            corrosion_percent = float(mask_patch.mean() * 100)

            # Если оба файла уже существуют, повторно их не кодируем.
            # Если существует только один — пересоздаём оба для целостности.
            if image_path.exists() and mask_path.exists():
                skipped_existing += 1
            else:
                image_patch = extract_patch(image, y, x)

                Image.fromarray(image_patch).save(
                    image_path,
                    format="PNG",
                    compress_level=1
                )

                Image.fromarray(mask_patch * 255).save(
                    mask_path,
                    format="PNG",
                    compress_level=1
                )
                saved_now += 1

            manifest_rows.append({
                "patch": patch_name,
                "source": source,
                "original_image": image_name,
                "split": split,
                "x": x,
                "y": y,
                "original_width": width,
                "original_height": height,
                "corrosion_percent": round(corrosion_percent, 4)
            })

            print(
                f"    [{patch_number}/{total_for_image}] "
                f"{patch_name}",
                flush=True
            )

    print(
        f"{image_name}: всего {patch_number} патчей; "
        f"создано сейчас: {saved_now}; уже существовало: "
        f"{skipped_existing}",
        flush=True
    )

    return patch_number


# ============================================================
# ОБРАБОТКА OSTRAVA
# ============================================================

def process_ostrava_split(source_split, output_split):
    images_dir = OSTRAVA_ROOT / source_split / "images"
    masks_dir = OSTRAVA_ROOT / source_split / "masks"
    image_files = sorted(images_dir.glob("*.jpg"))

    total_patches = 0
    print(f"\nOSTRAVA: {source_split}", flush=True)

    for image_path in image_files:
        if (
            source_split == "train"
            and image_path.stem in EXCLUDED_OSTRAVA_TRAIN
        ):
            print(
                f"[SKIP] Ostrava: {image_path.name}",
                flush=True
            )
            continue

        mask_path = masks_dir / f"{image_path.stem}.png"
        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        image = load_image(image_path)
        mask = load_ostrava_mask(mask_path)

        count = save_image_patches(
            image=image,
            mask=mask,
            source="ostrava",
            split=output_split,
            image_name=image_path.stem
        )
        total_patches += count

    print(
        f"Всего патчей Ostrava ({source_split}): {total_patches}",
        flush=True
    )


# ============================================================
# ОБРАБОТКА VIRGINIA TECH
# ============================================================

def process_virginia_split(source_split, output_split):
    base = VIRGINIA_ROOT / "original" / source_split
    images_dir = base / "images"
    masks_dir = base / "masks"

    image_files = sorted(
        images_dir.glob("*.jpeg"),
        key=lambda path: int(path.stem)
    )

    total_patches = 0
    skipped_pairs = 0
    print(f"\\nVIRGINIA TECH: {source_split}", flush=True)

    for image_path in image_files:
        # Известная проблемная пара: 233.jpeg и её маска имеют
        # разные размеры. Исключаем её из Train без удаления файлов.
        if (
            source_split == "Train"
            and image_path.stem in EXCLUDED_VIRGINIA_TRAIN
        ):
            print(
                f"[SKIP] Virginia Tech: {image_path.name} "
                f"(заранее исключено)",
                flush=True
            )
            skipped_pairs += 1
            continue

        mask_path = masks_dir / f"{image_path.stem}.png"
        if not mask_path.exists():
            print(
                f"[SKIP] Virginia Tech: для {image_path.name} "
                f"не найдена маска {mask_path.name}",
                flush=True
            )
            skipped_pairs += 1
            continue

        image = load_image(image_path)
        mask = load_virginia_mask(mask_path)

        # В датасете могут встречаться и другие пары с разными
        # размерами. Не растягиваем маску автоматически: это может
        # нарушить геометрию разметки. Пропускаем только эту пару.
        if image.shape[:2] != mask.shape:
            print(
                f"[SKIP] Virginia Tech: {image_path.name} — "
                f"изображение {image.shape[:2]}, маска {mask.shape}",
                flush=True
            )
            skipped_pairs += 1
            continue

        count = save_image_patches(
            image=image,
            mask=mask,
            source="virginia",
            split=output_split,
            image_name=image_path.stem
        )
        total_patches += count

    print(
        f"Всего патчей Virginia Tech ({source_split}): "
        f"{total_patches}; пропущено проблемных пар: {skipped_pairs}",
        flush=True
    )


# ============================================================
# MANIFEST
# ============================================================

def save_manifest():
    manifest_path = OUTPUT_ROOT / "manifest.csv"
    fieldnames = [
        "patch",
        "source",
        "original_image",
        "split",
        "x",
        "y",
        "original_width",
        "original_height",
        "corrosion_percent"
    ]

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"\nManifest сохранён: {manifest_path}", flush=True)


# ============================================================
# ПРОВЕРКА РЕЗУЛЬТАТОВ
# ============================================================

def print_summary():
    print("\n" + "=" * 65)
    print("ИТОГОВАЯ СТАТИСТИКА V8")
    print("=" * 65)

    for split in ["train", "validation", "test_ostrava", "test_virginia"]:
        images_dir = OUTPUT_ROOT / split / "images"
        masks_dir = OUTPUT_ROOT / split / "masks"

        images = list(images_dir.glob("*.png")) if images_dir.exists() else []
        masks = list(masks_dir.glob("*.png")) if masks_dir.exists() else []

        print(f"\n{split}")
        print(f"Изображений: {len(images)}")
        print(f"Масок:       {len(masks)}")

        if len(images) != len(masks):
            raise RuntimeError(
                f"Количество изображений и масок не совпадает в {split}"
            )

        image_names = {path.name for path in images}
        mask_names = {path.name for path in masks}
        if image_names != mask_names:
            raise RuntimeError(
                f"Имена изображений и масок не совпадают в {split}"
            )


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("ПОДГОТОВКА DATASET V8", flush=True)
    print("=" * 65)

    # ВАЖНО: существующая папка теперь разрешена.
    # Скрипт пропустит уже готовые пары патчей и продолжит обработку.
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    process_ostrava_split("train", "train")
    process_ostrava_split("validation", "validation")
    process_ostrava_split("test", "test_ostrava")

    process_virginia_split("Train", "train")
    process_virginia_split("Test", "test_virginia")

    save_manifest()
    print_summary()

    print("\n" + "=" * 65)
    print("ПОДГОТОВКА V8 ЗАВЕРШЕНА")
    print("=" * 65)


if __name__ == "__main__":
    main()
