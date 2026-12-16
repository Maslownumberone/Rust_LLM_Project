
from pathlib import Path

import torch

from src.datasets.dataset import CorrosionDataset
from src.models.unet import UNet


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_unet.pth"
)

THRESHOLD = 0.5



def calculate_metrics(true_mask, pred_mask):

    tp = ((true_mask == 1) & (pred_mask == 1)).sum().item()
    fp = ((true_mask == 0) & (pred_mask == 1)).sum().item()
    fn = ((true_mask == 1) & (pred_mask == 0)).sum().item()

    true_pixels = (true_mask == 1).sum().item()
    pred_pixels = (pred_mask == 1).sum().item()

    epsilon = 1e-7

    # Если обе маски пустые, они полностью совпадают
    if true_pixels == 0 and pred_pixels == 0:
        dice = 1.0
        iou = 1.0
        precision = 1.0
        recall = 1.0

    else:
        dice = (
            2 * tp
        ) / (
            2 * tp + fp + fn + epsilon
        )

        iou = tp / (
            tp + fp + fn + epsilon
        )

        precision = tp / (
            tp + fp + epsilon
        )

        # Если в эталоне нет коррозии, Recall
        # математически не определён.
        recall = (
            tp / (tp + fn)
            if true_pixels > 0
            else float("nan")
        )

    total_pixels = true_mask.numel()

    true_percent = (
        true_pixels / total_pixels * 100
    )

    pred_percent = (
        pred_pixels / total_pixels * 100
    )

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "true_percent": true_percent,
        "pred_percent": pred_percent,
        "true_pixels": true_pixels,
        "pred_pixels": pred_pixels,
        "tp": tp,
        "fp": fp,
        "fn": fn
    }



def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Устройство:", device)

    dataset = CorrosionDataset("validation")

    model = UNet().to(device)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}"
        )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    positive_results = []
    negative_results = []

    with torch.no_grad():
        for index in range(len(dataset)):

            image, mask = dataset[index]

            image = image.unsqueeze(0).to(device)

            logits = model(image)

            probabilities = torch.sigmoid(logits)

            prediction = (
                probabilities >= THRESHOLD
            ).float()

            true_mask = (
                mask[0].cpu()
            )

            pred_mask = (
                prediction[0, 0].cpu()
            )

            metrics = calculate_metrics(
                true_mask,
                pred_mask
            )

            result = {
                "index": index,
                **metrics
            }

            if metrics["true_pixels"] > 0:
                positive_results.append(result)
            else:
                negative_results.append(result)

    # Сначала показываем самые проблемные фрагменты
    positive_results.sort(
        key=lambda x: x["dice"]
    )

    print("\n========================================")
    print("ХУДШИЕ ФРАГМЕНТЫ С КОРОЗИЕЙ")
    print("========================================")

    for result in positive_results[:15]:

        print(
            f"Индекс: {result['index']:3d} | "
            f"Эталон: {result['true_percent']:9.5f}% | "
            f"Модель: {result['pred_percent']:9.5f}% | "
            f"Dice: {result['dice']:.4f} | "
            f"IoU: {result['iou']:.4f} | "
            f"Recall: {result['recall']:.4f} | "
            f"TP: {result['tp']} | "
            f"FP: {result['fp']} | "
            f"FN: {result['fn']}"
        )

    # Показываем ложные срабатывания на чистых фрагментах
    negative_results.sort(
        key=lambda x: x["pred_percent"],
        reverse=True
    )

    print("\n========================================")
    print("ЛОЖНЫЕ СРАБАТЫВАНИЯ НА ЧИСТЫХ ФРАГМЕНТАХ")
    print("========================================")

    for result in negative_results[:10]:

        print(
            f"Индекс: {result['index']:3d} | "
            f"Предсказанная коррозия: "
            f"{result['pred_percent']:.5f}% | "
            f"Пикселей: {result['pred_pixels']}"
        )

    print("\nВсего фрагментов с коррозией:",
          len(positive_results))

    print("Всего фрагментов без коррозии:",
          len(negative_results))


if __name__ == "__main__":
    main()
