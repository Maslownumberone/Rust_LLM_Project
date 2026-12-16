
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class UNetResNet34(nn.Module):
    """
    U-Net с предобученным ResNet34 Encoder.

    Input:
        [B, 3, H, W]

    Output:
        [B, 1, H, W] — logits
    """

    def __init__(self, pretrained=True):
        super().__init__()

        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=1,
            activation=None,
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = UNetResNet34(pretrained=True).to(device)

    x = torch.randn(2, 3, 512, 512).to(device)

    with torch.no_grad():
        output = model(x)

    print("Device:", device)
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)
    print(
        "Parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}"
    )
    print("GPU memory allocated:",
          f"{torch.cuda.memory_allocated() / 1024**2:.1f} MB"
          if device.type == "cuda" else "N/A")
