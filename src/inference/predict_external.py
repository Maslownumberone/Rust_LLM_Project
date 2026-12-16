"""
УСТАРЕЛО. Используйте src.inference.predict.

Старый скрипт жёстко использовал best_unet_v4.pth, порог 0.8,
чёрный padding и не применял нормализацию. Теперь он только
перенаправляет вызов в единый инференс, сохраняя старый дефолт
(модель v4), чтобы существующие команды не ломались.

    python -m src.inference.predict_external photo.jpg
"""

import sys

from src.inference.predict import main


def main_legacy(argv=None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)

    has_model = any(
        item == "--model" or item.startswith("--model=")
        for item in args
    )

    if not has_model:
        args = ["--model", "unet_v4", *args]

    print(
        "[DEPRECATED] predict_external.py оставлен для совместимости. "
        "Используйте: python -m src.inference.predict photo.jpg"
    )

    main(args)


if __name__ == "__main__":
    main_legacy()
