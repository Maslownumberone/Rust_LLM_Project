"""
Метрики бинарной сегментации без зависимости от torch.

Все скрипты оценки используют одни и те же формулы, чтобы macro-
и micro-метрики больше не расходились между отчётами.
"""

import numpy as np


def compute_counts(
    probabilities: np.ndarray,
    target: np.ndarray,
    threshold: float,
    valid: np.ndarray | None = None,
) -> dict[str, int]:
    """TP/FP/FN на пикселях. valid=False — пиксель игнорируется."""

    prediction = probabilities >= threshold
    truth = target.astype(bool)

    if valid is not None:
        prediction = prediction[valid]
        truth = truth[valid]

    tp = int(np.count_nonzero(prediction & truth))
    fp = int(np.count_nonzero(prediction & ~truth))
    fn = int(np.count_nonzero(~prediction & truth))

    return {"tp": tp, "fp": fp, "fn": fn}


def metrics_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    """
    Dice/IoU/P/R из счётчиков.

    Пустая маска и пустое предсказание считаются идеальным совпадением
    (Dice=1), а не нулём: иначе macro-среднее несправедливо падает на
    изображениях без дефекта.
    """

    union = 2 * tp + fp + fn

    dice = 1.0 if union == 0 else (2.0 * tp) / union
    iou = 1.0 if (tp + fp + fn) == 0 else tp / (tp + fp + fn)

    precision = (
        1.0 if (tp + fp) == 0 else tp / (tp + fp)
    )
    recall = (
        1.0 if (tp + fn) == 0 else tp / (tp + fn)
    )

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
    }


def evaluate_image(
    probabilities: np.ndarray,
    target: np.ndarray,
    threshold: float,
    valid: np.ndarray | None = None,
) -> dict[str, float | int]:
    counts = compute_counts(
        probabilities,
        target,
        threshold,
        valid=valid,
    )

    result: dict[str, float | int] = dict(counts)
    result.update(metrics_from_counts(**counts))

    return result


def macro_average(rows: list[dict]) -> dict[str, float]:
    if not rows:
        raise ValueError("Нет строк для macro-среднего")

    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("dice", "iou", "precision", "recall")
    }


def micro_average(rows: list[dict]) -> dict[str, float]:
    if not rows:
        raise ValueError("Нет строк для micro-среднего")

    tp = sum(int(row["tp"]) for row in rows)
    fp = sum(int(row["fp"]) for row in rows)
    fn = sum(int(row["fn"]) for row in rows)

    return metrics_from_counts(tp, fp, fn)


def bootstrap_ci(
    values: list[float],
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Перцентильный bootstrap-интервал для среднего."""

    if not values:
        return (float("nan"), float("nan"))

    if len(values) == 1:
        return (float(values[0]), float(values[0]))

    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)

    indices = rng.integers(
        0,
        len(array),
        size=(n_boot, len(array)),
    )

    means = array[indices].mean(axis=1)

    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [alpha, 1.0 - alpha])

    return float(lower), float(upper)
