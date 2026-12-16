"""Быстрые тесты чистой логики: тайлинг и метрики (без torch)."""

import unittest

import numpy as np

from src.evaluation.metrics import (
    compute_counts,
    evaluate_image,
    macro_average,
    micro_average,
)
from src.inference.tiling import (
    blend_tiles,
    extract_tiles,
    make_blend_window,
    pad_for_tiles,
)


class TilingTest(unittest.TestCase):
    def test_constant_image_reconstructs(self):
        image = np.full((1300, 900, 3), 77, dtype=np.uint8)
        patch_size = 512
        overlap = 0.25
        stride = int(round(patch_size * (1 - overlap)))

        padded, (height, width) = pad_for_tiles(
            image,
            patch_size,
            stride,
        )
        tiles, positions = extract_tiles(
            padded,
            patch_size,
            stride,
        )
        window = make_blend_window(patch_size, overlap)

        probabilities = [
            np.full((patch_size, patch_size), 0.7, dtype=np.float32)
            for _ in tiles
        ]

        result = blend_tiles(
            probabilities,
            positions,
            padded.shape[:2],
            window,
        )

        self.assertEqual(result.shape, padded.shape[:2])
        np.testing.assert_allclose(result, 0.7, atol=1e-5)
        self.assertEqual(
            result[:height, :width].shape,
            (1300, 900),
        )

    def test_small_image_is_padded_to_patch(self):
        image = np.full((300, 200, 3), 10, dtype=np.uint8)
        patch_size = 512
        stride = 384

        padded, _ = pad_for_tiles(image, patch_size, stride)
        tiles, positions = extract_tiles(
            padded,
            patch_size,
            stride,
        )
        window = make_blend_window(patch_size, 0.25)

        probabilities = [
            np.full((patch_size, patch_size), 0.2, dtype=np.float32)
            for _ in tiles
        ]

        result = blend_tiles(
            probabilities,
            positions,
            padded.shape[:2],
            window,
        )

        self.assertEqual(result.shape, (512, 512))
        np.testing.assert_allclose(result, 0.2, atol=1e-5)


class MetricsTest(unittest.TestCase):
    def test_perfect_prediction(self):
        probabilities = np.array(
            [[0.9, 0.1], [0.8, 0.2]],
            dtype=np.float32,
        )
        target = np.array(
            [[1, 0], [1, 0]],
            dtype=np.uint8,
        )

        metrics = evaluate_image(probabilities, target, 0.5)

        self.assertEqual(metrics["tp"], 2)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["fn"], 0)
        self.assertAlmostEqual(metrics["dice"], 1.0)

    def test_ignore_pixels(self):
        probabilities = np.array(
            [[0.9, 0.1], [0.8, 0.2]],
            dtype=np.float32,
        )
        target = np.array(
            [[1, 0], [1, 0]],
            dtype=np.uint8,
        )
        valid = np.array(
            [[True, True], [False, False]],
        )

        counts = compute_counts(
            probabilities,
            target,
            0.5,
            valid=valid,
        )

        self.assertEqual(counts, {"tp": 1, "fp": 0, "fn": 0})

    def test_empty_masks(self):
        probabilities = np.zeros((4, 4), dtype=np.float32)
        target = np.zeros((4, 4), dtype=np.uint8)

        metrics = evaluate_image(probabilities, target, 0.5)

        self.assertEqual(metrics["dice"], 1.0)
        self.assertEqual(metrics["iou"], 1.0)

    def test_macro_and_micro(self):
        rows = [
            {
                "tp": 2,
                "fp": 0,
                "fn": 0,
                "dice": 1.0,
                "iou": 1.0,
                "precision": 1.0,
                "recall": 1.0,
            },
            {
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "dice": 1.0,
                "iou": 1.0,
                "precision": 1.0,
                "recall": 1.0,
            },
        ]

        self.assertAlmostEqual(
            macro_average(rows)["dice"],
            1.0,
        )
        self.assertAlmostEqual(
            micro_average(rows)["dice"],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
