
import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """
    Функция потерь Dice.
    Оценивает совпадение предсказанной маски
    с настоящей маской.
    """

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        # Преобразуем логиты в вероятности
        probabilities = torch.sigmoid(logits)

        # Преобразуем тензоры к удобному виду
        probabilities = probabilities.reshape(
            probabilities.shape[0], -1
        )

        targets = targets.reshape(
            targets.shape[0], -1
        )

        # Пересечение предсказанной и настоящей масок
        intersection = (probabilities * targets).sum(dim=1)

        # Суммарная площадь двух масок
        denominator = (
            probabilities.sum(dim=1)
            + targets.sum(dim=1)
        )

        dice = (
            2 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    """
    Комбинация BCE Loss и Dice Loss.
    """

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):

        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)

        total_loss = (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )

        return total_loss
