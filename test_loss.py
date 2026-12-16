
import torch

from src.models.losses import CombinedLoss


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Искусственные предсказания модели
    logits = torch.randn(
        2, 1, 512, 512,
        device=device,
        requires_grad=True
    )

    # Искусственная бинарная маска
    targets = torch.randint(
        0, 2,
        (2, 1, 512, 512),
        device=device
    ).float()

    criterion = CombinedLoss()

    loss = criterion(logits, targets)

    # Проверяем обратное распространение ошибки
    loss.backward()

    print("Устройство:", device)
    print("Размер предсказания:", logits.shape)
    print("Размер маски:", targets.shape)
    print("Значение Loss:", loss.item())
    print("Градиенты рассчитаны:", logits.grad is not None)


if __name__ == "__main__":
    main()
