"""Shared binary-classification metrics for AI-text detection.

Label convention:
    0 = human-written text
    1 = AI-generated text
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def _as_binary_labels(values: Iterable[int]) -> np.ndarray:
    labels = np.asarray(list(values), dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError("Labels must be a one-dimensional sequence.")
    if labels.size == 0:
        raise ValueError("Labels must not be empty.")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("Labels must contain only 0 (human) and 1 (AI).")
    return labels


def _as_probabilities(values: Iterable[float]) -> np.ndarray:
    probabilities = np.asarray(list(values), dtype=np.float64)
    if probabilities.ndim != 1:
        raise ValueError("Probabilities must be a one-dimensional sequence.")
    if probabilities.size == 0:
        raise ValueError("Probabilities must not be empty.")
    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities must contain only finite values.")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("Probabilities must lie in the interval [0, 1].")
    return probabilities


def probabilities_to_predictions(
    ai_probabilities: Iterable[float], threshold: float = 0.5
) -> np.ndarray:
    """Convert P(AI) values into binary predictions."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must lie in the interval [0, 1].")
    probabilities = _as_probabilities(ai_probabilities)
    return (probabilities >= threshold).astype(np.int64)


def calculate_binary_metrics(
    y_true: Iterable[int],
    ai_probabilities: Iterable[float],
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Calculate the common metrics used by every project model.

    AUROC is returned as NaN if ``y_true`` contains only one class. All
    precision, recall, and F1 divisions use zero rather than raising when a
    class has no predicted samples.
    """
    true = _as_binary_labels(y_true)
    probabilities = _as_probabilities(ai_probabilities)
    if len(true) != len(probabilities):
        raise ValueError(
            "y_true and ai_probabilities must contain the same number of values."
        )

    predicted = probabilities_to_predictions(probabilities, threshold)
    tn, fp, fn, tp = confusion_matrix(true, predicted, labels=[0, 1]).ravel()

    precision, recall, per_class_f1, support = precision_recall_fscore_support(
        true,
        predicted,
        labels=[0, 1],
        zero_division=0,
    )

    auroc = (
        float(roc_auc_score(true, probabilities))
        if np.unique(true).size == 2
        else float("nan")
    )

    return {
        "threshold": float(threshold),
        "sample_count": int(len(true)),
        "accuracy": float(accuracy_score(true, predicted)),
        "macro_f1": float(f1_score(true, predicted, average="macro")),
        "auroc": auroc,
        "average_recall": float(np.mean(recall)),
        "human_precision": float(precision[0]),
        "human_recall": float(recall[0]),
        "human_f1": float(per_class_f1[0]),
        "human_support": int(support[0]),
        "ai_precision": float(precision[1]),
        "ai_recall": float(recall[1]),
        "ai_f1": float(per_class_f1[1]),
        "ai_support": int(support[1]),
        "true_human": int(tn),
        "human_predicted_as_ai": int(fp),
        "ai_predicted_as_human": int(fn),
        "true_ai": int(tp),
    }


def select_threshold_by_macro_f1(
    y_true: Iterable[int],
    ai_probabilities: Iterable[float],
    candidate_thresholds: Iterable[float] | None = None,
) -> tuple[float, float]:
    """Select a classification threshold using validation Macro F1.

    The default search evaluates thresholds 0.05 through 0.95 in increments
    of 0.01. If multiple thresholds have the same score, the threshold closest
    to 0.50 is selected; any remaining tie is resolved by the lower threshold.

    Returns:
        ``(best_threshold, best_validation_macro_f1)``
    """
    true = _as_binary_labels(y_true)
    probabilities = _as_probabilities(ai_probabilities)
    if len(true) != len(probabilities):
        raise ValueError(
            "y_true and ai_probabilities must contain the same number of values."
        )
    if np.unique(true).size != 2:
        raise ValueError("Threshold selection requires both human and AI labels.")

    if candidate_thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    else:
        thresholds = np.asarray(list(candidate_thresholds), dtype=np.float64)
        if thresholds.ndim != 1 or thresholds.size == 0:
            raise ValueError("candidate_thresholds must be a nonempty sequence.")
        if not np.isfinite(thresholds).all():
            raise ValueError("Candidate thresholds must be finite.")
        if ((thresholds < 0.0) | (thresholds > 1.0)).any():
            raise ValueError("Candidate thresholds must lie in [0, 1].")
        thresholds = np.unique(thresholds)

    scored: list[tuple[float, float]] = []
    for threshold in thresholds:
        predicted = (probabilities >= threshold).astype(np.int64)
        score = float(f1_score(true, predicted, average="macro"))
        scored.append((score, float(threshold)))

    best_score = max(score for score, _ in scored)
    tied_thresholds = [
        threshold
        for score, threshold in scored
        if np.isclose(score, best_score, rtol=0.0, atol=1e-12)
    ]
    best_threshold = min(tied_thresholds, key=lambda value: (abs(value - 0.5), value))
    return float(best_threshold), float(best_score)
