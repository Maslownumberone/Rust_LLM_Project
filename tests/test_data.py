"""Тесты чтения масок и подготовки патчей (без torch)."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.datasets.prepare_dataset_v9 import (
    load_ostrava_mask,
    load_virginia_mask,
    save_patches,
)


class MaskReadingTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_virginia_palette_is_not_grayscale(self):
        # Индексы 0..3, а grayscale-цвета палитры совсем другие.
        palette = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]
        palette += [0] * (768 - len(palette))

        array = np.zeros((20, 20), dtype=np.uint8)
        array[5:10, 5:10] = 2

        image = Image.new("P", (20, 20), 0)
        image.putpalette(palette)
        image.putdata(array.flatten().tolist())

        path = self.root / "mask.png"
        image.save(path)

        binary = load_virginia_mask(path, "binary")
        ignore = load_virginia_mask(path, "ignore")

        self.assertEqual(int(binary[7, 7]), 1)
        self.assertEqual(int(binary[0, 0]), 0)
        self.assertEqual(int(ignore[7, 7]), 1)
        self.assertEqual(int(ignore[0, 0]), 255)

    def test_ostrava_green_mask(self):
        array = np.zeros((10, 10, 3), dtype=np.uint8)
        array[2:4, 2:4] = [61, 245, 61]

        path = self.root / "ostrava.png"
        Image.fromarray(array).save(path)

        mask = load_ostrava_mask(path)

        self.assertEqual(int(mask[3, 3]), 1)
        self.assertEqual(int(mask[0, 0]), 0)


class SavePatchesTest(unittest.TestCase):
    def test_fully_ignored_patches_are_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            image = np.full((600, 700, 3), 120, dtype=np.uint8)
            mask = np.full((600, 700), 255, dtype=np.uint8)
            mask[100:300, 150:450] = 1

            rows = []

            save_patches(
                image=image,
                mask=mask,
                source="virginia",
                split="train",
                image_name="demo",
                output_root=root,
                patch_size=512,
                manifest_rows=rows,
                overwrite=True,
                mask_pad_value=255,
                skip_fully_ignored=True,
            )

            self.assertEqual(len(rows), 1)
            self.assertGreater(rows[0]["valid_percent"], 0)

            saved_mask = np.asarray(
                Image.open(root / "train" / "masks" / rows[0]["patch"])
            )
            self.assertTrue(set(np.unique(saved_mask)) <= {0, 1, 255})


if __name__ == "__main__":
    unittest.main()
