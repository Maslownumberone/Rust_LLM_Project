
import random

import torch
import torchvision.transforms.functional as TF


def augment_image_and_mask(image, mask):
    """
    Аугментация изображения и маски.

    На входе допускаются PIL Image или Tensor.
    На выходе:
        image: Tensor [3, H, W]
        mask:  Tensor [1, H, W]
    """

    # Преобразуем изображение PIL в Tensor
    if not isinstance(image, torch.Tensor):
        image = TF.to_tensor(image)

    # Преобразуем маску PIL в Tensor
    if not isinstance(mask, torch.Tensor):
        mask = TF.to_tensor(mask)

    # Маска должна иметь один канал
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)

    if mask.shape[0] == 3:
        mask = mask[:1]

    # Приводим маску к бинарному виду
    mask = (mask > 0.5).float()

    # 1. Горизонтальное отражение
    if random.random() < 0.5:
        image = TF.hflip(image)
        mask = TF.hflip(mask)

    # 2. Вертикальное отражение
    if random.random() < 0.5:
        image = TF.vflip(image)
        mask = TF.vflip(mask)

    # 3. Поворот на 90, 180 или 270 градусов
    if random.random() < 0.5:
        k = random.randint(1, 3)

        image = torch.rot90(
            image,
            k=k,
            dims=[1, 2]
        )

        mask = torch.rot90(
            mask,
            k=k,
            dims=[1, 2]
        )

    # 4. Изменение яркости
    if random.random() < 0.5:
        factor = random.uniform(0.8, 1.2)

        image = TF.adjust_brightness(
            image,
            factor
        )

    # 5. Изменение контраста
    if random.random() < 0.5:
        factor = random.uniform(0.8, 1.2)

        image = TF.adjust_contrast(
            image,
            factor
        )

    # 6. Изменение насыщенности
    if random.random() < 0.5:
        factor = random.uniform(0.8, 1.2)

        image = TF.adjust_saturation(
            image,
            factor
        )

    # Ограничиваем значения изображения
    image = torch.clamp(image, 0.0, 1.0)

    return image, mask
