
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GT_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "corrosion-in-industrial-complexes-in-ostrava"
    / "test" / "masks" / "01.png"
)

PRED_PATH = PROJECT_ROOT / "results" / "corrosion_mask.png"

# Загружаем эталонную маску
with Image.open(GT_PATH) as image:
    gt = np.asarray(image.convert("L")) > 0

# Загружаем предсказание
with Image.open(PRED_PATH) as image:
    pred = np.asarray(image.convert("L")) > 0

if gt.shape != pred.shape:
    raise ValueError("Размеры масок не совпадают!")

tp = np.logical_and(gt, pred).sum()
fp = np.logical_and(~gt, pred).sum()
fn = np.logical_and(gt, ~pred).sum()

dice = 2 * tp / (2 * tp + fp + fn + 1e-7)
iou = tp / (tp + fp + fn + 1e-7)
precision = tp / (tp + fp + 1e-7)
recall = tp / (tp + fn + 1e-7)

gt_percent = gt.mean() * 100
pred_percent = pred.mean() * 100

print("\nСРАВНЕНИЕ С ЭТАЛОННОЙ РАЗМЕТКОЙ")
print("-" * 45)
print(f"Dice:      {dice:.4f}")
print(f"IoU:       {iou:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"GT:        {gt_percent:.2f}%")
print(f"Pred:      {pred_percent:.2f}%")
print(f"Разница:   {pred_percent - gt_percent:+.2f} п.п.")
