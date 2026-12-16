"""
Загрузка моделей по имени.

Единая точка входа и для обучения, и для инференса, и для оценки.
Раньше каждый скрипт сам создавал модель и сам разбирал формат
чекпоинта — из-за этого инференс мог незаметно использовать не ту
архитектуру или не применять ImageNet-нормализацию.
"""

from pathlib import Path

import torch
import torch.nn as nn

from src.config import (
    ModelSpec,
    get_checkpoint_path,
    get_model_spec,
)


def build_model(
    spec: ModelSpec,
    pretrained: bool = False,
) -> nn.Module:
    """Создаёт архитектуру без загрузки весов."""

    if spec.architecture == "unet":
        from src.models.unet import UNet

        return UNet()

    if spec.architecture == "resnet34":
        from src.models.unet_resnet34 import UNetResNet34

        return UNetResNet34(pretrained=pretrained)

    raise ValueError(
        f"Неизвестная архитектура: {spec.architecture!r}"
    )


def _extract_state_dict(checkpoint) -> dict:
    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Чекпоинт должен быть state_dict или словарём "
            "с ключом model_state_dict/state_dict."
        )

    for key in ("model_state_dict", "state_dict"):
        if key in checkpoint:
            return checkpoint[key]

    return checkpoint


def _clean_state_dict(state_dict: dict) -> dict:
    cleaned = {}

    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value

    return cleaned


def _load_state_dict(
    model: nn.Module,
    state_dict: dict,
    strict: bool = True,
) -> None:
    state_dict = _clean_state_dict(state_dict)

    try:
        model.load_state_dict(state_dict, strict=strict)
        return
    except RuntimeError as error:
        # Некоторые чекпоинты сохранены от «голого» smp.Unet,
        # без обёртки UNetResNet34. Пробуем добавить префикс model.
        if all(not key.startswith("model.") for key in state_dict):
            prefixed = {
                f"model.{key}": value
                for key, value in state_dict.items()
            }

            try:
                model.load_state_dict(prefixed, strict=strict)
                return
            except RuntimeError:
                pass

        raise RuntimeError(
            "Не удалось загрузить веса. Проверьте, что чекпоинт "
            "соответствует архитектуре.\n"
            f"Исходная ошибка: {error}"
        ) from error


def load_model(
    model_name: str | ModelSpec | None = None,
    device: str | torch.device = "cpu",
    checkpoint_path: str | Path | None = None,
    strict: bool = True,
) -> tuple[nn.Module, dict]:
    """
    Загружает модель и возвращает (model, metadata).

    metadata содержит epoch/val_dice/val_loss, если они были
    сохранены в чекпоинте.
    """

    spec = (
        model_name
        if isinstance(model_name, ModelSpec)
        else get_model_spec(model_name)
    )

    path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else get_checkpoint_path(spec)
    )

    if not path.exists():
        raise FileNotFoundError(
            f"Чекпоинт не найден: {path}"
        )

    device = torch.device(device)

    model = build_model(spec, pretrained=False)

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    state_dict = _extract_state_dict(checkpoint)
    _load_state_dict(model, state_dict, strict=strict)

    model.to(device)
    model.eval()

    metadata = {}

    if isinstance(checkpoint, dict):
        metadata = {
            key: value
            for key, value in checkpoint.items()
            if key not in (
                "model_state_dict",
                "state_dict",
                "optimizer_state_dict",
            )
        }

    metadata["checkpoint"] = str(path)
    metadata["model_name"] = spec.name
    metadata["architecture"] = spec.architecture
    metadata["normalize"] = spec.normalize

    return model, metadata


def count_parameters(model: nn.Module) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
