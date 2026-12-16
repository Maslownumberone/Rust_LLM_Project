
import torch

from src.models.unet import UNet


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Устройство:", device)

    model = UNet().to(device)

    # Имитация RGB-фотографии размером 512x512
    test_image = torch.randn(
        1, 3, 512, 512
    ).to(device)

    with torch.no_grad():
        output = model(test_image)

    print("Размер входа:", test_image.shape)
    print("Размер выхода:", output.shape)
    print("Количество параметров:", sum(
        p.numel() for p in model.parameters()
    ))

    probabilities = torch.sigmoid(output)

    print(
        "Диапазон вероятностей:",
        probabilities.min().item(),
        probabilities.max().item()
    )


if __name__ == "__main__":
    main()
