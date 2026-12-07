"""Save standardized evaluation artifacts for AI-text classifiers."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.evaluation.metrics import (
    calculate_binary_metrics,
    probabilities_to_predictions,
)


def _json_safe(value: Any) -> Any:
    """Convert NumPy values and non-finite floats into JSON-safe values."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_confusion_matrix(
    metrics: Mapping[str, float | int],
    output_path: Path,
    title: str,
) -> None:
    """Save a confusion matrix with human/AI labels."""
    matrix = np.array(
        [
            [metrics["true_human"], metrics["human_predicted_as_ai"]],
            [metrics["ai_predicted_as_human"], metrics["true_ai"]],
        ],
        dtype=np.int64,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Human", "AI"],
        yticklabels=["Human", "AI"],
        ax=axis,
    )
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def evaluate_and_save(
    *,
    y_true: Iterable[int],
    ai_probabilities: Iterable[float],
    metadata: pd.DataFrame,
    output_dir: str | Path,
    model_name: str,
    dataset_name: str,
    split_name: str,
    threshold: float,
    seed: int,
    training_seconds: float | None = None,
    inference_seconds: float | None = None,
    parameter_count: int | None = None,
    extra_run_information: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate predictions and save metrics, predictions, and a figure.

    ``metadata`` should normally contain ``sample_id``, ``question_id``, and
    ``domain``. Any additional metadata columns are retained in the prediction
    file, but raw text is deliberately excluded to keep result files compact.
    """
    true = np.asarray(list(y_true), dtype=np.int64)
    probabilities = np.asarray(list(ai_probabilities), dtype=np.float64)

    if len(true) != len(probabilities) or len(true) != len(metadata):
        raise ValueError(
            "y_true, ai_probabilities, and metadata must have equal lengths."
        )
    if "sample_id" not in metadata.columns:
        raise ValueError("metadata must contain a sample_id column.")
    if not metadata["sample_id"].is_unique:
        raise ValueError("metadata sample_id values must be unique.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = calculate_binary_metrics(true, probabilities, threshold)
    predictions = probabilities_to_predictions(probabilities, threshold)

    excluded_columns = {"text", "label", "label_name", "split"}
    retained_columns = [
        column for column in metadata.columns if column not in excluded_columns
    ]
    prediction_table = metadata.loc[:, retained_columns].reset_index(drop=True).copy()
    prediction_table["true_label"] = true
    prediction_table["ai_probability"] = probabilities
    prediction_table["predicted_label"] = predictions
    prediction_table["correct"] = predictions == true

    run_information: dict[str, Any] = {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "split_name": split_name,
        "seed": int(seed),
        "threshold": float(threshold),
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "parameter_count": parameter_count,
    }
    if extra_run_information:
        overlap = set(run_information).intersection(extra_run_information)
        if overlap:
            raise ValueError(
                "extra_run_information may not replace standard fields: "
                f"{sorted(overlap)}"
            )
        run_information.update(extra_run_information)

    result = {
        **{key: _json_safe(value) for key, value in run_information.items()},
        **{key: _json_safe(value) for key, value in metrics.items()},
    }

    metrics_path = output_dir / "metrics.json"
    predictions_path = output_dir / "predictions.parquet"
    confusion_matrix_path = output_dir / "confusion_matrix.png"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")

    prediction_table.to_parquet(predictions_path, index=False)
    save_confusion_matrix(
        metrics,
        confusion_matrix_path,
        title=f"{model_name} — {dataset_name} {split_name}",
    )

    print(f"Saved metrics: {metrics_path}")
    print(f"Saved predictions: {predictions_path}")
    print(f"Saved confusion matrix: {confusion_matrix_path}")
    return result
