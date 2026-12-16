
import os
import csv
import random
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.unet_resnet34 import UNetResNet34
from src.datasets.dataset_v8 import CorrosionDatasetV8

# ============================================================
# CONFIG
# ============================================================

SEED = 42

BATCH_SIZE = 8
EPOCHS = 30
PATIENCE = 7

ENCODER_LR = 1e-5
DECODER_LR = 1e-4
WEIGHT_DECAY = 1e-4

NUM_WORKERS = 0

CHECKPOINT_DIR = "models/checkpoints"

OUTPUT_DIR = "outputs/training_resnet34_normalized"

BEST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "best_unet_resnet34_normalized.pth"
)

LAST_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "last_unet_resnet34_normalized.pth"
)

HISTORY_FILE = os.path.join(
    OUTPUT_DIR,
    "history.csv"
)

IMAGENET_MEAN = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

IMAGENET_STD = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


def normalize_images(images):
    mean = IMAGENET_MEAN.to(
        device=images.device,
        dtype=images.dtype
    )

    std = IMAGENET_STD.to(
        device=images.device,
        dtype=images.dtype
    )

    return (images - mean) / std

# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# LOSS
# ============================================================

class DiceLoss(nn.Module):

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        probabilities = torch.sigmoid(logits)

        probabilities = probabilities.contiguous()
        targets = targets.contiguous()

        intersection = (probabilities * targets).sum(
            dim=(1, 2, 3)
        )

        denominator = (
            probabilities.sum(dim=(1, 2, 3))
            + targets.sum(dim=(1, 2, 3))
        )

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):

    def __init__(self):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):

        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)

        return 0.5 * bce_loss + 0.5 * dice_loss


# ============================================================
# METRICS
# ============================================================

@torch.no_grad()
def calculate_metrics(logits, masks, threshold=0.5):

    predictions = (
        torch.sigmoid(logits) >= threshold
    ).float()

    tp = (predictions * masks).sum()
    fp = (predictions * (1 - masks)).sum()
    fn = ((1 - predictions) * masks).sum()

    eps = 1e-7

    dice = (2 * tp + eps) / (
        2 * tp + fp + fn + eps
    )

    iou = (tp + eps) / (
        tp + fp + fn + eps
    )

    precision = (tp + eps) / (
        tp + fp + eps
    )

    recall = (tp + eps) / (
        tp + fn + eps
    )

    return {
        "dice": dice.item(),
        "iou": iou.item(),
        "precision": precision.item(),
        "recall": recall.item()
    }


# ============================================================
# TRAINING
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device
):

    model.train()

    total_loss = 0.0

    progress = tqdm(loader, desc="Train")

    for images, masks in progress:

        images = images.to(device)
        masks = masks.to(device)

        images = normalize_images(images)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = criterion(logits, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    return total_loss / len(loader)


# ============================================================
# VALIDATION
# ============================================================

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0

    total_tp = 0.0
    total_fp = 0.0
    total_fn = 0.0

    for images, masks in tqdm(loader, desc="Validation"):

        images = images.to(device)
        masks = masks.to(device)

        images = normalize_images(images)

        logits = model(images)

        loss = criterion(logits, masks)

        total_loss += loss.item()

        predictions = (
            torch.sigmoid(logits) >= 0.5
        ).float()

        total_tp += (predictions * masks).sum().item()
        total_fp += (predictions * (1 - masks)).sum().item()
        total_fn += ((1 - predictions) * masks).sum().item()

    eps = 1e-7

    dice = (2 * total_tp + eps) / (
        2 * total_tp + total_fp + total_fn + eps
    )

    iou = (total_tp + eps) / (
        total_tp + total_fp + total_fn + eps
    )

    precision = (total_tp + eps) / (
        total_tp + total_fp + eps
    )

    recall = (total_tp + eps) / (
        total_tp + total_fn + eps
    )

    return {
        "loss": total_loss / len(loader),
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall
    }


# ============================================================
# MAIN
# ============================================================

def main():

    set_seed(SEED)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 60)
    print("U-NET RESNET34 TRAINING")
    print("=" * 60)

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "VRAM:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / 1024**3,
                2
            ),
            "GB"
        )

    # --------------------------------------------------------
    # DATASETS
    # --------------------------------------------------------

    train_dataset = CorrosionDatasetV8(
        split="train",
        augment=True,
        source="ostrava"
    )

    val_dataset = CorrosionDatasetV8(
        split="validation",
        augment=False,
        source="ostrava"
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda")
    )

    print("Train patches:", len(train_dataset))
    print("Validation patches:", len(val_dataset))
    print("Batch size:", BATCH_SIZE)

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = UNetResNet34(
        pretrained=True
    ).to(device)

    # --------------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------------

    encoder_parameters = list(
        model.model.encoder.parameters()
    )

    encoder_ids = {
        id(parameter)
        for parameter in encoder_parameters
    }

    decoder_parameters = [
        parameter
        for parameter in model.parameters()
        if id(parameter) not in encoder_ids
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_parameters,
                "lr": ENCODER_LR
            },
            {
                "params": decoder_parameters,
                "lr": DECODER_LR
            }
        ],
        weight_decay=WEIGHT_DECAY
    )

    criterion = CombinedLoss()

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    best_val_loss = float("inf")
    best_dice = 0.0
    patience_counter = 0

    history = []

    for epoch in range(1, EPOCHS + 1):

        print("\n" + "=" * 60)
        print(f"EPOCH {epoch}/{EPOCHS}")
        print("=" * 60)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device
        )

        val_metrics = validate(
            model,
            val_loader,
            criterion,
            device
        )

        val_loss = val_metrics["loss"]

        print("\nRESULTS:")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")
        print(f"Dice:       {val_metrics['dice']:.4f}")
        print(f"IoU:        {val_metrics['iou']:.4f}")
        print(f"Precision:  {val_metrics['precision']:.4f}")
        print(f"Recall:     {val_metrics['recall']:.4f}")

        if device.type == "cuda":
            peak_memory = (
                torch.cuda.max_memory_allocated()
                / 1024**3
            )

            print(f"Peak VRAM:  {peak_memory:.2f} GB")

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "dice": val_metrics["dice"],
            "iou": val_metrics["iou"],
            "precision": val_metrics["precision"],
            "recall": val_metrics["recall"]
        })

        # Save last checkpoint
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_dice": val_metrics["dice"]
            },
            LAST_CHECKPOINT
        )

        # Best checkpoint by validation loss
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_dice = val_metrics["dice"]
            patience_counter = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_dice": val_metrics["dice"]
                },
                BEST_CHECKPOINT
            )

            print("\nBest checkpoint saved.")

        else:
            patience_counter += 1

            print(
                f"No improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        # Save training history
        with open(
            HISTORY_FILE,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=history[0].keys()
            )

            writer.writeheader()
            writer.writerows(history)

        if patience_counter >= PATIENCE:

            print("\nEarly stopping.")

            break

    print("\n" + "=" * 60)
    print("TRAINING FINISHED")
    print("=" * 60)

    print("Best validation loss:", round(best_val_loss, 4))
    print("Dice at best loss:", round(best_dice, 4))
    print("Best checkpoint:", BEST_CHECKPOINT)
    print("History:", HISTORY_FILE)


if __name__ == "__main__":
    main()
