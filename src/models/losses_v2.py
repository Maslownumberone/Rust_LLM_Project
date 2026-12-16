
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# FOCAL TVERSKY LOSS
# ============================================================

class FocalTverskyLoss(nn.Module):

    def __init__(
        self,
        alpha=0.5,
        beta=0.5,
        gamma=0.75,
        smooth=1e-7
    ):
        super().__init__()

        if alpha < 0 or beta < 0:
            raise ValueError(
                "Alpha и beta должны быть неотрицательными."
            )

        if alpha + beta == 0:
            raise ValueError(
                "Alpha и beta не могут одновременно быть нулевыми."
            )

        if gamma <= 0:
            raise ValueError(
                "Gamma должна быть положительной."
            )

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits, targets):

        # Проверяем размеры входных данных
        if logits.shape != targets.shape:
            raise ValueError(
                f"Размеры logits и targets не совпадают: "
                f"{logits.shape} и {targets.shape}"
            )

        # Переводим logits в вероятности
        probabilities = torch.sigmoid(logits)

        # Преобразуем маски к типу вероятностей
        targets = targets.float()

        # Считаем метрики отдельно для каждого изображения
        dimensions = (1, 2, 3)

        tp = torch.sum(
            probabilities * targets,
            dim=dimensions
        )

        fp = torch.sum(
            probabilities * (1 - targets),
            dim=dimensions
        )

        fn = torch.sum(
            (1 - probabilities) * targets,
            dim=dimensions
        )

        # Индекс Tversky
        tversky_index = (
            tp + self.smooth
        ) / (
            tp
            + self.alpha * fp
            + self.beta * fn
            + self.smooth
        )

        # Focal Tversky Loss
        loss = torch.pow(
            1 - tversky_index,
            self.gamma
        )

        return loss.mean()


# ============================================================
# COMBINED LOSS: BCE + DICE
# ============================================================

class DiceLoss(nn.Module):

    def __init__(self, smooth=1e-7):
        super().__init__()

        self.smooth = smooth

    def forward(self, logits, targets):

        probabilities = torch.sigmoid(logits)

        targets = targets.float()

        dimensions = (1, 2, 3)

        intersection = torch.sum(
            probabilities * targets,
            dim=dimensions
        )

        denominator = (
            torch.sum(probabilities, dim=dimensions)
            + torch.sum(targets, dim=dimensions)
        )

        dice = (
            2 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        return (1 - dice).mean()


class CombinedLoss(nn.Module):

    def __init__(
        self,
        bce_weight=0.5,
        dice_weight=0.5
    ):
        super().__init__()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

    def forward(self, logits, targets):

        bce_loss = self.bce(
            logits,
            targets.float()
        )

        dice_loss = self.dice(
            logits,
            targets
        )

        return (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )


# ============================================================
# ГОТОВЫЕ КОНФИГУРАЦИИ ЭКСПЕРИМЕНТОВ
# ============================================================

def create_focal_tversky_a():

    # Усиливаем штраф за пропуск коррозии
    return FocalTverskyLoss(
        alpha=0.3,
        beta=0.7,
        gamma=0.75
    )


def create_focal_tversky_b():

    # Усиливаем штраф за ложное обнаружение коррозии
    return FocalTverskyLoss(
        alpha=0.7,
        beta=0.3,
        gamma=0.75
    )
