
import matplotlib.pyplot as plt
import torch
import torchvision.transforms.functional as TF

from src.datasets.dataset import CorrosionDataset


def to_image_tensor(data):
    """Преобразует PIL Image или Tensor в Tensor."""

    if isinstance(data, torch.Tensor):
        return data

    return TF.to_tensor(data)


def to_mask_tensor(data):
    """Преобразует маску в бинарный Tensor."""

    if not isinstance(data, torch.Tensor):
        # Сначала переводим RGB-маску в оттенки серого
        data = TF.to_grayscale(data, num_output_channels=1)
        data = TF.to_tensor(data)

    if data.ndim == 2:
        data = data.unsqueeze(0)

    if data.shape[0] == 3:
        data = TF.rgb_to_grayscale(data)

    return (data > 0.5).float()


def main():

    original_dataset = CorrosionDataset(
        "train",
        augment=False
    )

    augmented_dataset = CorrosionDataset(
        "train",
        augment=True
    )

    # Ищем фрагмент, в котором есть и коррозия, и фон
    index = None

    for i in range(len(original_dataset)):
        _, candidate_mask = original_dataset[i]

        candidate_mask = to_mask_tensor(candidate_mask)

        if candidate_mask.unique().numel() == 2:
            index = i
            break

    if index is None:
        raise RuntimeError(
            "Не найден фрагмент с двумя классами маски"
        )

    print("Выбран индекс:", index)
    original_image, original_mask = original_dataset[index]
    augmented_image, augmented_mask = augmented_dataset[index]

    # Преобразуем исходные данные в Tensor
    original_image = to_image_tensor(original_image)
    original_mask = to_mask_tensor(original_mask)

    # Преобразуем аугментированные данные в Tensor
    augmented_image = to_image_tensor(augmented_image)
    augmented_mask = to_mask_tensor(augmented_mask)

    print(
        "\nДоля коррозии до аугментации:",
        original_mask.mean().item() * 100,
        "%"
    )

    print(
        "Доля коррозии после аугментации:",
        augmented_mask.mean().item() * 100,
        "%"
    )



    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 10)
    )

    axes[0, 0].imshow(
        original_image.permute(1, 2, 0).numpy()
    )
    axes[0, 0].set_title("Исходная фотография")

    axes[0, 1].imshow(
        original_mask[0].numpy(),
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[0, 1].set_title("Исходная маска")

    axes[1, 0].imshow(
        augmented_image.permute(1, 2, 0).numpy()
    )
    axes[1, 0].set_title("Аугментированная фотография")

    axes[1, 1].imshow(
        augmented_mask[0].numpy(),
        cmap="gray",
        vmin=0,
        vmax=1
    )
    axes[1, 1].set_title("Аугментированная маска")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    print("\nПРОВЕРКА РАЗМЕРОВ")

    print("Исходная фотография:", original_image.shape)
    print("Аугментированная фотография:", augmented_image.shape)

    print("Исходная маска:", original_mask.shape)
    print("Аугментированная маска:", augmented_mask.shape)

    print("\nЗначения исходной маски:", original_mask.unique())
    print("Значения новой маски:", augmented_mask.unique())


if __name__ == "__main__":
    main()
