"""
Единый скрипт обучения U-Net / U-Net-ResNet34 на датасете v9.

Что исправлено по сравнению со старыми train_v*.py:
  * один скрипт вместо восьми;
  * поддержка ignore-масок (255) для Virginia;
  * выбор чекпоинта по macro Dice на validation, а не по loss;
  * корректная нормализация ResNet34;
  * опциональное 50/50-балансирование источников;
  * AMP, gradient clipping, scheduler, resume;
  * в чекпоинт пишутся архитектура и тип нормализации.

Примеры:

    # Чистый baseline на Ostrava (как лучший ResNet34)
    python -m src.training.train_unified ^
        --model resnet34 --train-sources ostrava --val-source ostrava

    # Смешанное обучение: Ostrava + Virginia, фон Virginia игнорируется
    python -m src.datasets.prepare_dataset_v9 --virginia-mode ignore
    python -m src.training.train_unified ^
        --model resnet34 --virginia-ignore ^
        --train-sources ostrava,virginia --val-source ostrava
"""

import argparse
import csv
import json
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    WeightedRandomSampler,
)
from tqdm import tqdm

from src.config import (
    CHECKPOINT_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
    OUTPUT_DIR,
    PROCESSED_V9,
    PROCESSED_V9_IGNORE,
    get_model_spec,
)
from src.datasets.dataset_v9 import CorrosionDatasetV9
from src.models.registry import build_model, count_parameters, load_model

# ============================================================
# LOSS
# ============================================================

class MaskedBCEDiceLoss(torch.nn.Module):
    """
    BCE + Dice только на валидных пикселях.

    Пиксели со значением 255 в маске в loss не попадают. Это важно
    для Virginia: фон вокруг полигонов не является разметкой.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
        )

        valid_sum = valid.sum().clamp_min(1.0)
        bce_loss = (bce * valid).sum() / valid_sum

        probabilities = torch.sigmoid(logits) * valid
        targets = targets * valid

        dims = (1, 2, 3)

        intersection = (probabilities * targets).sum(dims)
        denominator = (
            probabilities.sum(dims)
            + targets.sum(dims)
        ).clamp_min(self.smooth)

        dice_loss = (
            1.0
            - (2.0 * intersection + self.smooth) / denominator
        ).mean()

        return (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_images(
    images: torch.Tensor,
    spec,
) -> torch.Tensor:
    if spec.normalize == "none":
        return images

    mean = torch.tensor(
        IMAGENET_MEAN,
        dtype=images.dtype,
        device=images.device,
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD,
        dtype=images.dtype,
        device=images.device,
    ).view(1, 3, 1, 1)

    return (images - mean) / std


def amp_is_safe(model, spec, device) -> bool:
    """
    Проверяет, что fp16-автокаст не даёт NaN на этой связке.

    На torch 2.14 + CUDA 13 + GTX 1660 SUPER fp16-путь cuDNN
    возвращает NaN, хотя fp32 работает корректно.
    """

    if device.type != "cuda":
        return False

    was_training = model.training

    model.eval()

    try:
        with torch.inference_mode():
            probe = torch.rand(
                1, 3, 512, 512,
                device=device,
            )
            probe = normalize_images(probe, spec)

            with torch.autocast(
                device_type="cuda",
                enabled=True,
            ):
                output = model(probe)

        finite = bool(torch.isfinite(output).all().item())
    except Exception:  # noqa: BLE001
        finite = False
    finally:
        model.train(was_training)

    return finite


def create_optimizer(model, spec, args):
    if spec.architecture == "resnet34":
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

        groups = [
            {
                "params": encoder_parameters,
                "lr": args.encoder_lr,
            },
            {
                "params": decoder_parameters,
                "lr": args.lr,
            },
        ]
    else:
        groups = [
            {
                "params": model.parameters(),
                "lr": args.lr,
            }
        ]

    return torch.optim.AdamW(
        groups,
        weight_decay=args.weight_decay,
    )


def create_scheduler(optimizer, args):
    if args.scheduler == "none":
        return None

    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, args.epochs),
            eta_min=1e-7,
        )

    mode = "min" if args.select_metric == "val_loss" else "max"

    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=mode,
        factor=0.5,
        patience=2,
        min_lr=1e-7,
    )


def current_lr(optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


# ============================================================
# ОБУЧЕНИЕ И ВАЛИДАЦИЯ
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler,
    spec,
    device,
    args,
    epoch: int,
) -> float:
    model.train()

    total_loss = 0.0
    batches = 0

    progress = tqdm(loader, desc=f"Train {epoch}/{args.epochs}")

    for batch_index, (images, masks, valid) in enumerate(progress):
        if args.limit_batches and batch_index >= args.limit_batches:
            break

        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        images = normalize_images(images, spec)

        optimizer.zero_grad(set_to_none=True)

        use_amp = bool(args.amp and device.type == "cuda")

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp,
        ):
            logits = model(images)
            loss = criterion(logits, masks, valid)

        if use_amp:
            scaler.scale(loss).backward()

            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.grad_clip,
                )

            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()

            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    args.grad_clip,
                )

            optimizer.step()

        total_loss += float(loss.item())
        batches += 1

        progress.set_postfix(
            loss=f"{total_loss / max(1, batches):.4f}"
        )

    return total_loss / max(1, batches)


@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    spec,
    device,
    threshold: float,
    limit_batches: int = 0,
) -> dict:
    model.eval()

    total_loss = 0.0
    batches = 0

    total_tp = 0
    total_fp = 0
    total_fn = 0

    per_image_dice = []

    for batch_index, (images, masks, valid) in enumerate(tqdm(
        loader,
        desc="Validation",
    )):
        if limit_batches and batch_index >= limit_batches:
            break

        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)

        images = normalize_images(images, spec)

        logits = model(images)
        loss = criterion(logits, masks, valid)

        total_loss += float(loss.item())
        batches += 1

        probabilities = torch.sigmoid(logits)

        valid_mask = valid > 0.5
        predictions = (
            probabilities >= threshold
        ) & valid_mask

        targets = (masks > 0.5) & valid_mask

        total_tp += int((predictions & targets).sum().item())
        total_fp += int((predictions & ~targets).sum().item())
        total_fn += int((~predictions & targets).sum().item())

        for index in range(images.size(0)):
            image_valid = valid_mask[index, 0]

            if not bool(image_valid.any()):
                continue

            image_prediction = predictions[index, 0]
            image_target = targets[index, 0]

            tp = int(
                (image_prediction & image_target).sum().item()
            )
            fp = int(
                (image_prediction & ~image_target).sum().item()
            )
            fn = int(
                (~image_prediction & image_target).sum().item()
            )

            union = 2 * tp + fp + fn

            per_image_dice.append(
                1.0 if union == 0 else 2.0 * tp / union
            )

    union = 2 * total_tp + total_fp + total_fn

    micro_dice = (
        1.0 if union == 0 else 2.0 * total_tp / union
    )

    iou_union = total_tp + total_fp + total_fn
    micro_iou = (
        1.0 if iou_union == 0 else total_tp / iou_union
    )

    precision = (
        1.0
        if total_tp + total_fp == 0
        else total_tp / (total_tp + total_fp)
    )
    recall = (
        1.0
        if total_tp + total_fn == 0
        else total_tp / (total_tp + total_fn)
    )

    macro_dice = (
        float(np.mean(per_image_dice))
        if per_image_dice
        else 0.0
    )

    return {
        "loss": total_loss / max(1, batches),
        "micro_dice": float(micro_dice),
        "micro_iou": float(micro_iou),
        "precision": float(precision),
        "recall": float(recall),
        "macro_dice": macro_dice,
        "n_images": len(per_image_dice),
    }


# ============================================================
# ЧЕКПОИНТЫ
# ============================================================

def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    scaler,
    spec,
    epoch: int,
    metrics: dict,
    args,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model_name": spec.name,
            "architecture": spec.architecture,
            "normalize": spec.normalize,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": (
                scheduler.state_dict()
                if scheduler is not None
                else None
            ),
            "scaler_state_dict": scaler.state_dict(),
            "val_loss": metrics["loss"],
            "val_dice": metrics["micro_dice"],
            "val_macro_dice": metrics["macro_dice"],
            "config": vars(args),
        },
        path,
    )


def append_history(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# MAIN
# ============================================================

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Обучение модели на датасете v9",
    )

    parser.add_argument("--model", default="resnet34")
    parser.add_argument(
        "--train-sources",
        default="ostrava",
        help="Через запятую: ostrava,virginia",
    )
    parser.add_argument("--val-source", default="ostrava")
    parser.add_argument(
        "--holdout-images",
        default=None,
        help=(
            "Через запятую: изображения из --val-source, которые "
            "исключаются из train и добавляются в validation "
            "(например, 75 — дерево без коррозии)"
        ),
    )
    parser.add_argument(
        "--oversample-images",
        default=None,
        help=(
            "Через запятую: изображения, патчи которых чаще "
            "попадают в батч (например, 73,74 — дерево)"
        ),
    )
    parser.add_argument(
        "--oversample-factor",
        type=float,
        default=5.0,
        help="Во сколько раз поднять вес --oversample-images",
    )
    parser.add_argument("--data-root", default=None)
    parser.add_argument(
        "--virginia-ignore",
        action="store_true",
        help="Использовать data/processed_v9_ignore",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument(
        "--scheduler",
        choices=["plateau", "cosine", "none"],
        default="plateau",
    )
    parser.add_argument(
        "--select-metric",
        choices=["macro_dice", "micro_dice", "val_loss"],
        default="macro_dice",
    )
    parser.add_argument("--val-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Mixed precision на CUDA",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Не загружать ImageNet-веса энкодера",
    )
    parser.add_argument(
        "--balance-sources",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-balance-sources",
        dest="balance_sources",
        action="store_false",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR))
    parser.add_argument(
        "--init-from",
        default=None,
        help="Стартовать с весов чекпоинта (fine-tuning)",
    )
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--limit-batches",
        type=int,
        default=0,
        help="Для smoke-теста: ограничить число батчей",
    )
    parser.add_argument(
        "--limit-val-batches",
        type=int,
        default=0,
        help="Для smoke-теста: ограничить валидацию",
    )

    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    set_seed(args.seed)

    spec = get_model_spec(args.model)

    train_sources = [
        item.strip()
        for item in args.train_sources.split(",")
        if item.strip()
    ]

    holdout_images = [
        item.strip()
        for item in (args.holdout_images or "").split(",")
        if item.strip()
    ]

    oversample_images = [
        item.strip()
        for item in (args.oversample_images or "").split(",")
        if item.strip()
    ]

    unknown = set(train_sources) - {"ostrava", "virginia"}

    if unknown:
        raise SystemExit(
            f"Неизвестные источники: {sorted(unknown)}"
        )

    if args.data_root is not None:
        data_root = Path(args.data_root)
    elif args.virginia_ignore:
        data_root = PROCESSED_V9_IGNORE
    elif PROCESSED_V9.exists():
        data_root = PROCESSED_V9
    else:
        # Ostrava в ignore-датасете размечена полностью, поэтому
        # для baseline без Virginia подходит и он.
        data_root = PROCESSED_V9_IGNORE

        print(
            f"[INFO] {PROCESSED_V9} не найден, использую "
            f"{PROCESSED_V9_IGNORE}"
        )

    if (
        "virginia" in train_sources
        and not args.virginia_ignore
        and args.data_root is None
    ):
        print(
            "[WARN] Virginia используется в binary-режиме: "
            "неразмеченный фон считается отрицательным примером. "
            "Обычно нужен --virginia-ignore."
        )

    if not (data_root / "manifest.csv").exists():
        raise SystemExit(
            f"Нет manifest: {data_root / 'manifest.csv'}\n"
            "Сначала подготовьте данные:\n"
            "  python -m src.datasets.prepare_dataset_v9 "
            "--virginia-mode ignore"
        )

    run_name = args.run_name or f"{spec.name}_v9"
    output_dir = OUTPUT_DIR / f"training_{run_name}"
    checkpoint_dir = Path(args.checkpoint_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_path = checkpoint_dir / f"best_{run_name}.pth"
    last_path = checkpoint_dir / f"last_{run_name}.pth"
    history_path = output_dir / "history.csv"

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 70)
    print("ОБУЧЕНИЕ")
    print("=" * 70)
    print("Модель:       ", spec.name)
    print("Архитектура:  ", spec.architecture)
    print("Нормализация: ", spec.normalize)
    print("Данные:       ", data_root)
    print("Train:        ", train_sources)
    print("Validation:   ", args.val_source)
    print("Holdout:      ", ", ".join(holdout_images) or "—")
    print(
        "Oversample:   ",
        (
            f"{', '.join(oversample_images)} x{args.oversample_factor}"
            if oversample_images
            else "—"
        ),
    )
    print("Устройство:   ", device)
    print("Run:          ", run_name)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "VRAM:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / 1024**3,
                2,
            ),
            "GB",
        )

    train_dataset = CorrosionDatasetV9(
        split="train",
        augment=True,
        sources=train_sources,
        root=data_root,
        exclude_images=holdout_images,
    )

    val_dataset = CorrosionDatasetV9(
        split="validation",
        augment=False,
        source=args.val_source,
        root=data_root,
    )

    if holdout_images:
        holdout_dataset = CorrosionDatasetV9(
            split="train",
            augment=False,
            source=args.val_source,
            root=data_root,
            images=holdout_images,
        )

        val_dataset = ConcatDataset([val_dataset, holdout_dataset])

        print(
            "Holdout в validation:",
            ", ".join(holdout_images),
            f"({len(holdout_dataset)} патчей)",
        )

    sampler = None
    shuffle = True

    balance_sources = bool(
        args.balance_sources and len(train_sources) > 1
    )
    oversample_set = set(oversample_images)

    if balance_sources or oversample_set:
        counts = Counter(
            sample["source"]
            for sample in train_dataset.samples
        )

        weights = []

        for sample in train_dataset.samples:
            weight = (
                1.0 / counts[sample["source"]]
                if balance_sources
                else 1.0
            )

            if sample["original_image"] in oversample_set:
                weight *= args.oversample_factor

            weights.append(weight)

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )

        shuffle = False

        if balance_sources:
            print("Балансировка источников:", dict(counts))

        if oversample_set:
            present = {
                sample["original_image"]
                for sample in train_dataset.samples
            }

            missing = oversample_set - present

            if missing:
                print(
                    "[WARN] Нет в train для oversampling:",
                    ", ".join(sorted(missing)),
                )
            else:
                print(
                    "Oversampling:",
                    ", ".join(sorted(oversample_set)),
                    f"x{args.oversample_factor}",
                )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    if args.init_from:
        print("Инициализация весами:", args.init_from)

        model, _ = load_model(
            spec,
            device="cpu",
            checkpoint_path=args.init_from,
        )
    else:
        try:
            model = build_model(
                spec,
                pretrained=not args.no_pretrained,
            )
        except Exception as error:  # noqa: BLE001
            if args.no_pretrained:
                raise

            print(
                "[WARN] Не удалось загрузить ImageNet-веса "
                f"({type(error).__name__}: {error}). "
                "Продолжаю без предобучения."
            )
            model = build_model(spec, pretrained=False)

    model = model.to(device)

    if (
        args.amp
        and device.type == "cuda"
        and not amp_is_safe(model, spec, device)
    ):
        print(
            "[WARN] AMP даёт NaN на этой связке (fp16 cuDNN). "
            "Обучение продолжится без AMP."
        )
        args.amp = False

    print("Параметров:", f"{count_parameters(model):,}")

    optimizer = create_optimizer(model, spec, args)
    scheduler = create_scheduler(optimizer, args)
    criterion = MaskedBCEDiceLoss()

    try:
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=bool(args.amp and device.type == "cuda"),
        )
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(
            enabled=bool(args.amp and device.type == "cuda"),
        )

    start_epoch = 1

    if args.resume:
        resume_path = Path(args.resume)

        checkpoint = torch.load(
            resume_path,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(checkpoint["model_state_dict"])

        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        if (
            scheduler is not None
            and checkpoint.get("scheduler_state_dict")
        ):
            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

        start_epoch = int(checkpoint.get("epoch", 0)) + 1

        print(
            f"Продолжение с эпохи {start_epoch} "
            f"({resume_path})"
        )

    history: list[dict] = []

    best_value = (
        float("inf")
        if args.select_metric == "val_loss"
        else -float("inf")
    )
    best_epoch = 0
    patience_counter = 0

    for epoch in range(start_epoch, args.epochs + 1):
        started_at = time.time()

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            scaler=scaler,
            spec=spec,
            device=device,
            args=args,
            epoch=epoch,
        )

        metrics = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            spec=spec,
            device=device,
            threshold=args.val_threshold,
            limit_batches=args.limit_val_batches,
        )

        if scheduler is not None:
            if args.scheduler == "plateau":
                if args.select_metric == "val_loss":
                    scheduler_value = metrics["loss"]
                elif args.select_metric == "micro_dice":
                    scheduler_value = metrics["micro_dice"]
                else:
                    scheduler_value = metrics["macro_dice"]

                scheduler.step(scheduler_value)
            else:
                scheduler.step()

        elapsed = time.time() - started_at

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": metrics["loss"],
            "val_micro_dice": metrics["micro_dice"],
            "val_macro_dice": metrics["macro_dice"],
            "val_iou": metrics["micro_iou"],
            "val_precision": metrics["precision"],
            "val_recall": metrics["recall"],
            "lr": current_lr(optimizer),
            "time_sec": round(elapsed, 1),
        }

        history.append(row)
        append_history(history_path, history)

        print(
            f"\nЭпоха {epoch}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={metrics['loss']:.4f} | "
            f"micro Dice={metrics['micro_dice']:.4f} | "
            f"macro Dice={metrics['macro_dice']:.4f} | "
            f"P={metrics['precision']:.4f} | "
            f"R={metrics['recall']:.4f} | "
            f"{elapsed:.1f}s"
        )

        save_checkpoint(
            path=last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            spec=spec,
            epoch=epoch,
            metrics=metrics,
            args=args,
        )

        if args.select_metric == "val_loss":
            improved = metrics["loss"] < best_value
            current_value = metrics["loss"]
        else:
            current_value = metrics[args.select_metric]
            improved = current_value > best_value

        if improved:
            best_value = current_value
            best_epoch = epoch
            patience_counter = 0

            save_checkpoint(
                path=best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                spec=spec,
                epoch=epoch,
                metrics=metrics,
                args=args,
            )

            print(f"Лучший чекпоинт сохранён: {best_path}")
        else:
            patience_counter += 1

            print(
                f"Без улучшения: "
                f"{patience_counter}/{args.patience}"
            )

        if patience_counter >= args.patience:
            print("\nEarly stopping.")
            break

    summary = {
        "model": spec.name,
        "run_name": run_name,
        "data_root": str(data_root),
        "train_sources": train_sources,
        "val_source": args.val_source,
        "holdout_images": holdout_images,
        "oversample_images": oversample_images,
        "oversample_factor": args.oversample_factor,
        "epochs_requested": args.epochs,
        "epochs_done": len(history),
        "best_epoch": best_epoch,
        "best_value": best_value,
        "select_metric": args.select_metric,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history": str(history_path),
        "created_at": datetime.now().isoformat(
            timespec="seconds"
        ),
    }

    with open(
        output_dir / "summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n" + "=" * 70)
    print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("=" * 70)
    print("Лучшая эпоха:    ", best_epoch)
    print("Лучшее значение: ", round(float(best_value), 4))
    print("Чекпоинт:        ", best_path)
    print("История:         ", history_path)


if __name__ == "__main__":
    main()
