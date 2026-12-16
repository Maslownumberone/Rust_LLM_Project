
import torch

from src.models.losses_v2 import (
    FocalTverskyLoss,
    CombinedLoss,
    create_focal_tversky_a,
    create_focal_tversky_b
)


def test_loss(name, loss_function, logits, targets):

    logits_copy = logits.detach().clone()
    logits_copy.requires_grad_(True)

    loss = loss_function(
        logits_copy,
        targets
    )

    loss.backward()

    gradient = logits_copy.grad

    print(f"\n{name}")
    print(f"Loss: {loss.item():.6f}")
    print(f"Gradient exists: {gradient is not None}")

    if gradient is not None:
        print(
            f"Gradient finite: "
            f"{torch.isfinite(gradient).all().item()}"
        )

        print(
            f"Gradient mean: "
            f"{gradient.abs().mean().item():.8f}"
        )

    assert torch.isfinite(loss)
    assert gradient is not None
    assert torch.isfinite(gradient).all()


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Устройство: {device}")

    # Имитация выхода U-Net
    logits = torch.randn(
        2, 1, 512, 512,
        device=device
    )

    # Имитация бинарной маски
    targets = torch.randint(
        0, 2,
        (2, 1, 512, 512),
        device=device
    ).float()

    losses = {
        "Combined BCE + Dice": CombinedLoss(),
        "Focal Tversky A": create_focal_tversky_a(),
        "Focal Tversky B": create_focal_tversky_b(),
        "Focal Tversky standard": FocalTverskyLoss()
    }

    for name, loss_function in losses.items():

        test_loss(
            name,
            loss_function,
            logits,
            targets
        )

    print("\nВсе тесты успешно пройдены!")


if __name__ == "__main__":
    main()
