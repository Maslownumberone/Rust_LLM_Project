
from pathlib import Path
import csv
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageEnhance


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = PROJECT_ROOT / "data" / "processed_v8"

PATCH_SIZE = 512


class CorrosionDatasetV8(Dataset):

    def __init__(self, split="train", augment=False, source=None):

        self.split = split
        self.augment = augment and split == "train"

        self.images_dir = DATA_ROOT / split / "images"
        self.masks_dir = DATA_ROOT / split / "masks"
        self.manifest_path = DATA_ROOT / "manifest.csv"

        if not self.images_dir.exists():
            raise FileNotFoundError(self.images_dir)

        if not self.masks_dir.exists():
            raise FileNotFoundError(self.masks_dir)

        if not self.manifest_path.exists():
            raise FileNotFoundError(self.manifest_path)

        # Загружаем информацию о патчах.
        with open(
            self.manifest_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            self.samples = [
                row for row in reader
                if row["split"] == split
                and (
                    source is None
                    or row["source"] == source
                )
            ]

        if not self.samples:
            raise RuntimeError(
                f"В manifest нет записей "
                f"для split={split}, source={source}"
            )

        # Проверяем существование файлов.
        for sample in self.samples:

            image_path = (
                self.images_dir / sample["patch"]
            )

            mask_path = (
                self.masks_dir / sample["patch"]
            )

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

        print(
            f"Dataset V8 [{split}]: "
            f"{len(self.samples)} патчей"
        )

    def augment_pair(self, image, mask):

        # Горизонтальное отражение.
        if random.random() < 0.5:

            image = image.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

            mask = mask.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

        # Вертикальное отражение.
        if random.random() < 0.5:

            image = image.transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            )

            mask = mask.transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            )

        # Повороты на 90 градусов.
        if random.random() < 0.5:

            angle = random.choice([90, 180, 270])

            image = image.rotate(angle)
            mask = mask.rotate(angle)

        # Яркость.
        if random.random() < 0.5:

            factor = random.uniform(0.8, 1.2)

            image = ImageEnhance.Brightness(
                image
            ).enhance(factor)

        # Контрастность.
        if random.random() < 0.5:

            factor = random.uniform(0.8, 1.2)

            image = ImageEnhance.Contrast(
                image
            ).enhance(factor)

        # Насыщенность.
        if random.random() < 0.5:

            factor = random.uniform(0.8, 1.2)

            image = ImageEnhance.Color(
                image
            ).enhance(factor)

        return image, mask

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        image_path = (
            self.images_dir / sample["patch"]
        )

        mask_path = (
            self.masks_dir / sample["patch"]
        )

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        with Image.open(mask_path) as source:
            mask = source.convert("L")

        if image.size != (PATCH_SIZE, PATCH_SIZE):
            raise ValueError(
                f"Неверный размер изображения: {image_path}"
            )

        if mask.size != (PATCH_SIZE, PATCH_SIZE):
            raise ValueError(
                f"Неверный размер маски: {mask_path}"
            )

        if self.augment:
            image, mask = self.augment_pair(image, mask)

        image_array = (
            np.asarray(image, dtype=np.float32) / 255.0
        )

        mask_array = (
            np.asarray(mask, dtype=np.uint8) > 0
        ).astype(np.float32)

        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        mask_tensor = torch.from_numpy(
            mask_array[None, :, :].copy()
        )

        return image_tensor, mask_tensor
