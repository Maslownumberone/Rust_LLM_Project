"""
Нарезка изображения на патчи и обратная сборка.

Модуль не зависит от torch: его можно тестировать отдельно.
Поддерживает перекрытие патчей и взвешенное усреднение на швах.
"""

import numpy as np


def compute_padded_size(length: int, patch_size: int, stride: int) -> int:
    """Размер, до которого нужно дополнить ось, чтобы покрыть её патчами."""

    if length <= patch_size:
        return patch_size

    steps = int(np.ceil((length - patch_size) / stride))
    return patch_size + steps * stride


def pad_for_tiles(
    array: np.ndarray,
    patch_size: int,
    stride: int,
    mode: str = "edge",
) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Дополняет изображение/маску до размера, кратного шагу патчей.

    Возвращает (padded, (original_height, original_width)).
    Для изображений используем edge padding, для масок — constant.
    """

    height, width = array.shape[:2]

    padded_height = compute_padded_size(height, patch_size, stride)
    padded_width = compute_padded_size(width, patch_size, stride)

    pad_height = padded_height - height
    pad_width = padded_width - width

    if pad_height == 0 and pad_width == 0:
        return array, (height, width)

    pad_widths = [(0, pad_height), (0, pad_width)]

    if array.ndim == 3:
        pad_widths.append((0, 0))

    if mode == "constant":
        padded = np.pad(
            array,
            pad_widths,
            mode="constant",
            constant_values=0,
        )
    elif mode == "edge":
        padded = np.pad(array, pad_widths, mode="edge")
    else:
        padded = np.pad(array, pad_widths, mode=mode)

    return padded, (height, width)


def tile_positions(length: int, patch_size: int, stride: int) -> list[int]:
    """Позиции левого/верхнего края патчей вдоль одной оси."""

    if length < patch_size:
        return [0]

    return list(range(0, length - patch_size + 1, stride))


def make_blend_window(
    patch_size: int,
    overlap: float,
) -> np.ndarray:
    """
    Линейное окно для взвешенного усреднения перекрытий.

    При overlap=0 возвращает единицы (обычная склейка без швов).
    При overlap=0.25 соседние окна в зоне перекрытия суммируются в 1.
    """

    if overlap <= 0:
        return np.ones((patch_size, patch_size), dtype=np.float32)

    if overlap >= 0.9:
        raise ValueError("overlap должен быть меньше 0.9")

    ramp_size = max(1, int(round(patch_size * overlap)))

    ramp = np.ones(patch_size, dtype=np.float32)
    ramp[:ramp_size] = np.linspace(
        0.0,
        1.0,
        ramp_size,
        endpoint=False,
        dtype=np.float32,
    )
    ramp[-ramp_size:] = np.linspace(
        1.0,
        0.0,
        ramp_size,
        endpoint=False,
        dtype=np.float32,
    )

    # Нули на самом краю приводят к делению на ноль,
    # если патч единственный. Небольшой нижний порог это исправляет.
    ramp = np.maximum(ramp, 1e-3)

    return np.outer(ramp, ramp).astype(np.float32)


def extract_tiles(
    padded: np.ndarray,
    patch_size: int,
    stride: int,
) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    """Вырезает патчи из уже дополненного изображения."""

    height, width = padded.shape[:2]

    positions = [
        (y, x)
        for y in tile_positions(height, patch_size, stride)
        for x in tile_positions(width, patch_size, stride)
    ]

    tiles = [
        padded[y:y + patch_size, x:x + patch_size]
        for y, x in positions
    ]

    return tiles, positions


def blend_tiles(
    tiles: list[np.ndarray],
    positions: list[tuple[int, int]],
    shape: tuple[int, int],
    window: np.ndarray,
) -> np.ndarray:
    """
    Собирает карту из патчей с взвешенным усреднением.

    shape — размер дополненного изображения (height, width).
    """

    accumulator = np.zeros(shape, dtype=np.float32)
    weights = np.zeros(shape, dtype=np.float32)

    for tile, (y, x) in zip(tiles, positions):
        tile = tile.astype(np.float32, copy=False)

        height, width = tile.shape[:2]

        accumulator[y:y + height, x:x + width] += (
            tile * window[:height, :width]
        )
        weights[y:y + height, x:x + width] += window[:height, :width]

    return accumulator / np.maximum(weights, 1e-6)
