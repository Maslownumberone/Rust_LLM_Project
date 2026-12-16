
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.datasets.augmentations import augment_image_and_mask


class HardExamplesDataset(Dataset):
    """
    Dataset для трёх типов сложных примеров:
    hard_negatives, hard_positives, mixed.

    Структура:
    hard_examples_v6_refined/
        manifest.csv
        hard_negatives/
            rank_01_74.jpg_x1536_y1024/
                image.png
                ground_truth.png
        hard_positives/
        mixed/
    """

    VALID_CATEGORIES = {
        "hard_negatives",
        "hard_positives",
        "mixed",
    }

    def __init__(self, root_dir, augment=False):
        self.root_dir = Path(root_dir)
        self.augment = augment

        self.manifest_path = self.root_dir / "manifest.csv"

        if not self.manifest_path.exists():
            raise FileNotFoundError(self.manifest_path)

        self.manifest = pd.read_csv(self.manifest_path)

        required_columns = {
            "category",
            "source",
            "patch",
        }

        missing = required_columns - set(self.manifest.columns)

        if missing:
            raise ValueError(
                f"В manifest.csv отсутствуют столбцы: {missing}"
            )

        self.samples = []

        for _, row in self.manifest.iterrows():

            category = str(row["category"])
            source = str(row["source"])
            patch = str(row["patch"])

            if category not in self.VALID_CATEGORIES:
                raise ValueError(
                    f"Неизвестная категория: {category}"
                )

            category_dir = self.root_dir / category

            # Например:
            # rank_01_74.jpg_x1536_y1024
            pattern = f"*_{source}_{patch}"

            matching_dirs = list(
                category_dir.glob(pattern)
            )

            if len(matching_dirs) != 1:
                raise RuntimeError(
                    f"Для {category}/{source}/{patch} "
                    f"найдено папок: {len(matching_dirs)}"
                )

            sample_dir = matching_dirs[0]

            image_path = sample_dir / "image.png"
            mask_path = sample_dir / "ground_truth.png"

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

            self.samples.append({
                "category": category,
                "image": image_path,
                "mask": mask_path,
            })

        if not self.samples:
            raise RuntimeError("Сложные патчи не найдены.")

        self.print_statistics()

    def __len__(self):
        return len(self.samples)

    def print_statistics(self):

        print("\nHARD EXAMPLES DATASET")
        print("-" * 45)

        for category in sorted(self.VALID_CATEGORIES):

            count = sum(
                sample["category"] == category
                for sample in self.samples
            )

            print(f"{category}: {count}")

        print(f"Всего: {len(self.samples)}")

    def __getitem__(self, index):

        sample = self.samples[index]

        with Image.open(sample["image"]) as source:
            image = source.convert("RGB")

        with Image.open(sample["mask"]) as source:
            mask = source.convert("L")

        if image.size != (512, 512):
            raise ValueError(
                f"Неверный размер изображения: {sample['image']}"
            )

        if mask.size != (512, 512):
            raise ValueError(
                f"Неверный размер маски: {sample['mask']}"
            )

        image_array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        mask_array = np.asarray(
            mask,
            dtype=np.uint8
        )

        # Проверяем, что маска бинарная.
        unique_values = np.unique(mask_array)

        if not set(unique_values).issubset({0, 255}):
            raise ValueError(
                f"Маска содержит неожиданные значения: "
                f"{unique_values}"
            )

        mask_array = (
            mask_array > 0
        ).astype(np.float32)

        image_tensor = torch.from_numpy(
            image_array.transpose(2, 0, 1).copy()
        )

        mask_tensor = torch.from_numpy(
            mask_array[None, :, :].copy()
        )

        if self.augment:
            image_tensor, mask_tensor = augment_image_and_mask(
                image_tensor,
                mask_tensor
            )

        return image_tensor, mask_tensor
