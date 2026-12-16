
import torch
from torch.utils.data import DataLoader

from src.datasets.dataset import CorrosionDataset


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    batch_size = 2

    # Создаём три выборки
    train_dataset = CorrosionDataset("train")
    val_dataset = CorrosionDataset("validation")
    test_dataset = CorrosionDataset("test")

    # Создаём загрузчики
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    print("Устройство:", device)

    print("\nКоличество фрагментов:")
    print("Train:", len(train_dataset))
    print("Validation:", len(val_dataset))
    print("Test:", len(test_dataset))

    print("\nКоличество Batch:")
    print("Train:", len(train_loader))
    print("Validation:", len(val_loader))
    print("Test:", len(test_loader))

    # Получаем первую партию данных
    images, masks = next(iter(train_loader))

    print("\nПроверка первой партии:")
    print("Размер фотографий:", images.shape)
    print("Размер масок:", masks.shape)

    print("Тип фотографий:", images.dtype)
    print("Тип масок:", masks.dtype)

    print(
        "Диапазон фотографий:",
        images.min().item(),
        images.max().item()
    )

    print(
        "Значения маски:",
        torch.unique(masks)
    )


if __name__ == "__main__":
    main()
