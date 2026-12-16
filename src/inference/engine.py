"""
Инференс полного изображения: препроцессинг, патчи, нормализация.

Ключевое отличие от старых скриптов: здесь нормализация берётся из
описания модели, поэтому ResNet34 всегда получает ImageNet-mean/std,
а своя U-Net — сырые [0, 1].
"""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PATCH_SIZE,
    ModelSpec,
)
from src.inference.tiling import (
    blend_tiles,
    extract_tiles,
    make_blend_window,
    pad_for_tiles,
)


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Читает изображение, учитывая EXIF-ориентацию (важно для фото)."""

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        return np.asarray(image, dtype=np.uint8)


def _normalize_batch(
    batch: torch.Tensor,
    spec: ModelSpec,
) -> torch.Tensor:
    if spec.normalize == "none":
        return batch

    if spec.normalize == "imagenet":
        mean = torch.tensor(
            IMAGENET_MEAN,
            dtype=batch.dtype,
            device=batch.device,
        ).view(1, 3, 1, 1)

        std = torch.tensor(
            IMAGENET_STD,
            dtype=batch.dtype,
            device=batch.device,
        ).view(1, 3, 1, 1)

        return (batch - mean) / std

    raise ValueError(
        f"Неизвестный тип нормализации: {spec.normalize!r}"
    )


@torch.inference_mode()
def predict_probability_map(
    model: torch.nn.Module,
    image: np.ndarray,
    spec: ModelSpec,
    device: str | torch.device = "cuda",
    patch_size: int = PATCH_SIZE,
    overlap: float = 0.25,
    batch_size: int = 4,
    # На связке torch 2.14 + CUDA 13 + Turing fp16-путь cuDNN
    # возвращает NaN, поэтому по умолчанию считаем в fp32.
    amp: bool = False,
) -> np.ndarray:
    """
    Возвращает карту вероятностей размера исходного изображения.

    image — uint8 RGB [H, W, 3].
    """

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Ожидается RGB-изображение [H, W, 3], получено {image.shape}"
        )

    if not 0.0 <= overlap < 0.9:
        raise ValueError(
            f"overlap должен быть в диапазоне [0, 0.9), "
            f"получено {overlap}"
        )

    if patch_size <= 0:
        raise ValueError(
            f"patch_size должен быть положительным, получено {patch_size}"
        )

    device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    stride = max(1, int(round(patch_size * (1.0 - overlap))))

    padded, (original_height, original_width) = pad_for_tiles(
        image,
        patch_size=patch_size,
        stride=stride,
        mode="edge",
    )

    tiles, positions = extract_tiles(
        padded,
        patch_size=patch_size,
        stride=stride,
    )

    window = make_blend_window(patch_size, overlap)

    predictions: list[np.ndarray] = []

    use_amp = bool(amp and device.type == "cuda")

    for start in range(0, len(tiles), batch_size):
        batch = np.stack(tiles[start:start + batch_size])

        batch = (
            batch.astype(np.float32) / 255.0
        ).transpose(0, 3, 1, 2).copy()

        tensor = torch.from_numpy(batch).to(
            device,
            non_blocking=True,
        )

        tensor = _normalize_batch(tensor, spec)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp,
        ):
            logits = model(tensor)

        probabilities = torch.sigmoid(logits)

        if probabilities.ndim == 4:
            probabilities = probabilities[:, 0]

        predictions.extend(
            probabilities.float().cpu().numpy()
        )

    probability_map = blend_tiles(
        predictions,
        positions,
        shape=padded.shape[:2],
        window=window,
    )

    return probability_map[
        :original_height,
        :original_width,
    ]
