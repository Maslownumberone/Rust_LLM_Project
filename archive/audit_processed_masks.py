
import numpy as np

from src.datasets.dataset import CorrosionDataset


def audit_split(split):

    dataset = CorrosionDataset(
        split,
        augment=False
    )

    empty_masks = 0
    full_masks = 0
    total_positive = 0
    total_pixels = 0

    percentages = []

    for i in range(len(dataset)):

        _, mask = dataset[i]

        positive = int(mask.sum().item())
        pixels = mask.numel()

        percentage = positive / pixels * 100

        total_positive += positive
        total_pixels += pixels

        percentages.append(percentage)

        if positive == 0:
            empty_masks += 1

        if positive == pixels:
            full_masks += 1

    print(f"\nВЫБОРКА: {split}")
    print("=" * 45)

    print("Количество фрагментов:", len(dataset))
    print("Пустых масок:", empty_masks)
    print("Полностью белых масок:", full_masks)

    print(
        "Общая доля коррозии:",
        f"{total_positive / total_pixels * 100:.2f}%"
    )

    print(
        "Средняя доля коррозии на фрагмент:",
        f"{np.mean(percentages):.2f}%"
    )

    print(
        "Минимальная доля:",
        f"{np.min(percentages):.2f}%"
    )

    print(
        "Максимальная доля:",
        f"{np.max(percentages):.2f}%"
    )


def main():

    for split in ["train", "validation", "test"]:
        audit_split(split)


if __name__ == "__main__":
    main()
