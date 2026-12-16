
import torch
from torch.utils.data import DataLoader

from src.datasets.dataset import CorrosionDataset


def check_dataset(split, augment=False):

    print(f"\nПроверка: {split}")
    print("-" * 40)

    dataset = CorrosionDataset(
        split,
        augment=augment
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0
    )

    images, masks = next(iter(loader))

    print("Количество изображений:", len(dataset))
    print("Размер фотографий:", images.shape)
    print("Размер масок:", masks.shape)

    print("Тип фотографий:", images.dtype)
    print("Тип масок:", masks.dtype)

    print(
        "Диапазон фотографий:",
        images.min().item(),
        images.max().item()
    )

    print("Значения маски:", masks.unique())

    assert images.shape == (2, 3, 512, 512)
    assert masks.shape == (2, 1, 512, 512)

    assert images.dtype == torch.float32
    assert masks.dtype == torch.float32

    assert set(masks.unique().tolist()).issubset({0.0, 1.0})

    print("Проверка пройдена!")


def main():

    check_dataset("train", augment=True)
    check_dataset("validation", augment=False)
    check_dataset("test", augment=False)

    print("\nВсе проверки успешно завершены!")


if __name__ == "__main__":
    main()
