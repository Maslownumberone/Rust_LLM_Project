"""
Датасет v9: бинарные маски + ignore-области.

Формат маски:
    0   — фон (валидный отрицательный пример);
    1   — коррозия (положительный пример);
    255 — неразмеченная область (не участвует в loss и метриках).

Для Ostrava все пиксели валидны. Для Virginia в режиме
ignore-background фон не считается отрицательным примером, потому
что полигоны размечают только коррозию, а не всю фотографию.

Возвращает (image, mask, valid):
    image — float32 [3, H, W] в диапазоне [0, 1];
    mask  — float32 [1, H, W] {0, 1};
    valid — float32 [1, H, W] {0, 1}.
"""

import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from src.config import PROCESSED_V9

IGNORE_INDEX = 255


class CorrosionDatasetV9(Dataset):
    def __init__(
        self,
        split: str = "train",
        augment: bool = False,
        source: str | None = None,
        sources: list[str] | None = None,
        root: str | Path | None = None,
        images: list[str] | None = None,
        exclude_images: list[str] | None = None,
    ):
        self.split = split
        self.augment = bool(augment and split == "train")
        self.source = source
        self.sources = set(sources) if sources else None
        self.root = Path(root) if root is not None else PROCESSED_V9

        image_filter = (
            {str(item) for item in images}
            if images
            else None
        )
        excluded = (
            {str(item) for item in exclude_images}
            if exclude_images
            else set()
        )

        self.images_dir = self.root / split / "images"
        self.masks_dir = self.root / split / "masks"
        self.manifest_path = self.root / "manifest.csv"

        if not self.images_dir.exists():
            raise FileNotFoundError(self.images_dir)

        if not self.masks_dir.exists():
            raise FileNotFoundError(self.masks_dir)

        if not self.manifest_path.exists():
            raise FileNotFoundError(self.manifest_path)

        with open(
            self.manifest_path,
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            self.samples = [
                row
                for row in reader
                if row["split"] == split
                and (
                    source is None
                    or row["source"] == source
                )
                and (
                    self.sources is None
                    or row["source"] in self.sources
                )
                and (
                    image_filter is None
                    or row["original_image"] in image_filter
                )
                and row["original_image"] not in excluded
            ]

        if not self.samples:
            raise RuntimeError(
                f"В manifest нет записей для split={split}, "
                f"source={source}, sources={sources}, "
                f"images={images}, exclude_images={exclude_images}"
            )

        for sample in self.samples:
            image_path = self.images_dir / sample["patch"]
            mask_path = self.masks_dir / sample["patch"]

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

        counts = Counter(
            sample["source"] for sample in self.samples
        )

        counts_text = ", ".join(
            f"{name}={count}"
            for name, count in sorted(counts.items())
        )

        print(
            f"Dataset V9 [{split}]: {len(self.samples)} патчей "
            f"({counts_text})"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_pair(
        self,
        image: Image.Image,
        mask: Image.Image,
    ) -> tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

        if random.random() < 0.5:
            angle = random.choice([90, 180, 270])
            image = image.rotate(angle)
            mask = mask.rotate(angle)

        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)
            image = ImageEnhance.Brightness(image).enhance(factor)

        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)
            image = ImageEnhance.Contrast(image).enhance(factor)

        if random.random() < 0.5:
            factor = random.uniform(0.8, 1.2)
            image = ImageEnhance.Color(image).enhance(factor)

        return image, mask

    def __getitem__(self, index: int):
        sample = self.samples[index]

        image_path = self.images_dir / sample["patch"]
        mask_path = self.masks_dir / sample["patch"]

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        with Image.open(mask_path) as source:
            mask = source.convert("L")

        if image.size != mask.size:
            raise ValueError(
                f"Размеры изображения и маски не совпадают: "
                f"{image_path.name}"
            )

        if self.augment:
            image, mask = self._augment_pair(image, mask)

        image_array = (
            np.asarray(image, dtype=np.float32) / 255.0
        )

        mask_array = np.asarray(mask, dtype=np.uint8)

        unexpected = set(np.unique(mask_array).tolist()) - {
            0,
            1,
            IGNORE_INDEX,
        }

        if unexpected:
            raise ValueError(
                f"Неожиданные значения маски {mask_path.name}: "
                f"{sorted(unexpected)}. Ожидались 0, 1, 255. "
                "Пересоздайте датасет через prepare_dataset_v9.py."
            )

        valid = (mask_array != IGNORE_INDEX).astype(np.float32)
        binary = (mask_array == 1).astype(np.float32)

        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        mask_tensor = torch.from_numpy(binary[None, :, :].copy())
        valid_tensor = torch.from_numpy(valid[None, :, :].copy())

        return image_tensor, mask_tensor, valid_tensor
