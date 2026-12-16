"""
Единая конфигурация проекта.

Все пути строятся от корня репозитория, поэтому скрипты можно
запускать из любой директории:

    python -m src.inference.predict photo.jpg

Пороги в MODEL_SPECS подобраны на validation Ostrava. Для другого
домена (например, Virginia) порог нужно калибровать отдельно.
"""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = PROJECT_ROOT / "data"
RAW_OSTRAVA = (
    DATA_ROOT / "raw" / "corrosion-in-industrial-complexes-in-ostrava"
)
RAW_VIRGINIA = (
    DATA_ROOT / "raw" / "Corrosion Condition State Classification"
)

PROCESSED_V8 = DATA_ROOT / "processed_v8"
PROCESSED_V9 = DATA_ROOT / "processed_v9"
PROCESSED_V9_IGNORE = DATA_ROOT / "processed_v9_ignore"

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

PATCH_SIZE = 512
NUM_CLASSES = 1

# Значения, которые использовались при обучении ResNet34.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ModelSpec:
    """Описание модели: архитектура, веса, препроцессинг, порог."""

    name: str
    architecture: str  # "unet" | "resnet34"
    checkpoint: str
    normalize: str  # "none" | "imagenet"
    threshold: float
    description: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "resnet34": ModelSpec(
        name="resnet34",
        architecture="resnet34",
        checkpoint="best_unet_resnet34_normalized.pth",
        normalize="imagenet",
        threshold=0.55,
        description=(
            "U-Net + ResNet34 (ImageNet), обучен только на Ostrava. "
            "Ostrava test: macro Dice 0.827 @0.55."
        ),
    ),
    "resnet34_unnormalized": ModelSpec(
        name="resnet34_unnormalized",
        architecture="resnet34",
        checkpoint="best_unet_resnet34.pth",
        normalize="none",
        threshold=0.50,
        description=(
            "U-Net + ResNet34 без ImageNet-нормализации. "
            "Порог не калибровался — используйте только для сравнения."
        ),
    ),
    "unet_v4": ModelSpec(
        name="unet_v4",
        architecture="unet",
        checkpoint="best_unet_v4.pth",
        normalize="none",
        threshold=0.80,
        description=(
            "Своя U-Net, обучена на Ostrava. Проверена на test: "
            "Dice 0.862. Основной baseline."
        ),
    ),
    "unet_v4_hardneg_x2": ModelSpec(
        name="unet_v4_hardneg_x2",
        architecture="unet",
        checkpoint="best_unet_v4_hardneg_x2.pth",
        normalize="none",
        threshold=0.40,
        description=(
            "Fine-tuned U-Net v4 с умеренным oversampling hard negatives. "
            "Ostrava test: macro Dice 0.872 @0.40."
        ),
    ),
    "unet_v8": ModelSpec(
        name="unet_v8",
        architecture="unet",
        checkpoint="best_unet_v8.pth",
        normalize="none",
        threshold=0.90,
        description=(
            "Своя U-Net, дообучена на Ostrava + Virginia. "
            "На Ostrava test Dice 0.849."
        ),
    ),
    "unet_v3b": ModelSpec(
        name="unet_v3b",
        architecture="unet",
        checkpoint="best_unet_v3_b.pth",
        normalize="none",
        threshold=0.50,
        description="Старая U-Net v3B. Оставлена для воспроизводимости.",
    ),
}

DEFAULT_MODEL = "unet_v4_hardneg_x2"


def get_model_spec(name: str | None = None) -> ModelSpec:
    """Возвращает описание модели по имени (или модель по умолчанию)."""

    key = name or DEFAULT_MODEL

    if key not in MODEL_SPECS:
        available = ", ".join(sorted(MODEL_SPECS))
        raise KeyError(
            f"Неизвестная модель: {key!r}. Доступны: {available}"
        )

    return MODEL_SPECS[key]


def get_checkpoint_path(spec: ModelSpec) -> Path:
    return CHECKPOINT_DIR / spec.checkpoint
