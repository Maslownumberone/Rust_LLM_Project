
from src.datasets.dataset_v8 import CorrosionDatasetV8

train = CorrosionDatasetV8(
    split="train",
    augment=False,
    source="ostrava"
)

val = CorrosionDatasetV8(
    split="validation",
    augment=False,
    source="ostrava"
)

print("\nКоличество Train:", len(train))
print("Количество Validation:", len(val))

corrosion_indices = [
    i for i, sample in enumerate(train.samples)
    if float(sample["corrosion_percent"]) > 0
]

empty_indices = [
    i for i, sample in enumerate(train.samples)
    if float(sample["corrosion_percent"]) == 0
]

print("Патчей с коррозией:", len(corrosion_indices))
print("Пустых патчей:", len(empty_indices))

if not corrosion_indices:
    raise RuntimeError("Не найдено патчей с коррозией!")

index = corrosion_indices[0]
image, mask = train[index]

print("\nПроверяем патч с коррозией:")
print("Имя:", train.samples[index]["patch"])
print("Процент по manifest:", train.samples[index]["corrosion_percent"])
print("Размер изображения:", image.shape)
print("Размер маски:", mask.shape)
print("Значения маски:", mask.unique().tolist())
print("Фактическая доля коррозии:", mask.mean().item() * 100)
