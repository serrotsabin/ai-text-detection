"""Compute question-grouped bootstrap CIs for HC3 test Macro F1.

This script uses each model's already-saved test predictions. It resamples
question IDs with replacement, keeps all answers belonging to each sampled
question together, and reports percentile 95% confidence intervals.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


MODEL_PREDICTIONS = {
    "surface_only": Path(
        "results/surface_baseline/hc3_test/predictions.parquet"
    ),
    "logistic_regression": Path(
        "results/logistic_regression/hc3_test/predictions.parquet"
    ),
    "tfidf_mlp": Path("results/tfidf_mlp/hc3_test/predictions.parquet"),
    "text_cnn": Path("results/text_cnn/hc3_test/predictions.parquet"),
    "vanilla_rnn": Path(
        "results/vanilla_rnn/hc3_test/predictions.parquet"
    ),
    "bilstm": Path("results/bilstm/hc3_test/predictions.parquet"),
    "distilbert": Path("results/distilbert/hc3_test/predictions.parquet"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-data",
        type=Path,
        default=Path("data/processed/hc3_test.parquet"),
    )
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/tables/bootstrap_confidence_intervals.csv"),
    )
    return parser.parse_args()


def load_predictions(
    prediction_path: Path, test_metadata: pd.DataFrame
) -> pd.DataFrame:
    if not prediction_path.exists():
        raise FileNotFoundError(f"Missing predictions: {prediction_path}")

    predictions = pd.read_parquet(prediction_path)
    required = {"sample_id", "true_label", "predicted_label"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(
            f"{prediction_path} is missing columns: {sorted(missing)}"
        )

    predictions = predictions[
        ["sample_id", "true_label", "predicted_label"]
    ].copy()
    predictions["sample_id"] = predictions["sample_id"].astype(str)

    merged = predictions.merge(
        test_metadata,
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(test_metadata) or len(merged) != len(predictions):
        raise ValueError(
            f"Prediction/metadata mismatch for {prediction_path}: "
            f"predictions={len(predictions)}, metadata={len(test_metadata)}, "
            f"matched={len(merged)}"
        )
    if not np.array_equal(
        merged["true_label"].to_numpy(), merged["label"].to_numpy()
    ):
        raise ValueError(f"Label mismatch in {prediction_path}")
    return merged


def grouped_confusion_counts(data: pd.DataFrame) -> np.ndarray:
    """Return one [TN, FP, FN, TP] row per question."""
    actual = data["true_label"].to_numpy()
    predicted = data["predicted_label"].to_numpy()
    counts = pd.DataFrame(
        {
            "question_id": data["question_id"].to_numpy(),
            "tn": ((actual == 0) & (predicted == 0)).astype(np.int64),
            "fp": ((actual == 0) & (predicted == 1)).astype(np.int64),
            "fn": ((actual == 1) & (predicted == 0)).astype(np.int64),
            "tp": ((actual == 1) & (predicted == 1)).astype(np.int64),
        }
    )
    return counts.groupby("question_id", sort=True)[
        ["tn", "fp", "fn", "tp"]
    ].sum().to_numpy(dtype=np.int64)


def macro_f1_from_counts(counts: np.ndarray) -> np.ndarray:
    """Calculate binary Macro F1 from rows of [TN, FP, FN, TP]."""
    tn, fp, fn, tp = counts.T.astype(np.float64)
    human_denominator = 2 * tn + fp + fn
    ai_denominator = 2 * tp + fp + fn
    human_f1 = np.divide(
        2 * tn,
        human_denominator,
        out=np.zeros_like(tn),
        where=human_denominator != 0,
    )
    ai_f1 = np.divide(
        2 * tp,
        ai_denominator,
        out=np.zeros_like(tp),
        where=ai_denominator != 0,
    )
    return (human_f1 + ai_f1) / 2


def bootstrap_interval(
    question_counts: np.ndarray,
    iterations: int,
    rng: np.random.Generator,
    chunk_size: int = 250,
) -> tuple[float, float]:
    question_count = question_counts.shape[0]
    scores: list[np.ndarray] = []

    for start in range(0, iterations, chunk_size):
        current_size = min(chunk_size, iterations - start)
        sampled_indices = rng.integers(
            0,
            question_count,
            size=(current_size, question_count),
        )
        sampled_counts = question_counts[sampled_indices].sum(axis=1)
        scores.append(macro_f1_from_counts(sampled_counts))

    all_scores = np.concatenate(scores)
    lower, upper = np.quantile(all_scores, [0.025, 0.975])
    return float(lower), float(upper)


def main() -> None:
    args = parse_args()
    if args.iterations <= 0:
        raise ValueError("--iterations must be positive")

    test = pd.read_parquet(args.test_data)[
        ["sample_id", "question_id", "label"]
    ].copy()
    test["sample_id"] = test["sample_id"].astype(str)
    if test["sample_id"].duplicated().any():
        raise ValueError("Test sample IDs must be unique")

    rows = []
    for model_name, prediction_path in MODEL_PREDICTIONS.items():
        data = load_predictions(prediction_path, test)
        point_estimate = f1_score(
            data["true_label"], data["predicted_label"], average="macro"
        )
        question_counts = grouped_confusion_counts(data)
        # Reuse the same deterministic question resamples for every model.
        rng = np.random.default_rng(args.seed)
        lower, upper = bootstrap_interval(
            question_counts, args.iterations, rng
        )
        rows.append(
            {
                "model": model_name,
                "macro_f1": point_estimate,
                "ci_95_lower": lower,
                "ci_95_upper": upper,
                "bootstrap_iterations": args.iterations,
                "bootstrap_unit": "question_id",
                "seed": args.seed,
                "test_samples": len(data),
                "test_questions": question_counts.shape[0],
            }
        )
        print(
            f"{model_name:22s} Macro F1={point_estimate:.4f} "
            f"95% CI=[{lower:.4f}, {upper:.4f}]"
        )

    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
