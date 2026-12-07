"""Create reproducible qualitative error-analysis tables for HC3 and MAGE.

The script analyzes the strongest completed model under each evaluation:
TextCNN on the HC3 held-out test set and Vanilla RNN on the MAGE GPT-4
zero-shot transfer set. It does not retrain models or change predictions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = Path("results/tables/error_analysis")

EXPERIMENTS = (
    {
        "evaluation": "HC3 held-out test",
        "model": "distilbert",
        "data_path": Path("data/processed/hc3_test.parquet"),
        "prediction_path": Path(
            "results/distilbert/hc3_test/predictions.parquet"
        ),
    },
    {
        "evaluation": "MAGE GPT-4 zero-shot transfer",
        "model": "distilbert",
        "data_path": Path("data/processed/mage_ood_gpt_test.parquet"),
        "prediction_path": Path(
            "results/distilbert/mage_transfer/predictions.parquet"
        ),
    },
)


def clean_for_review(text: str) -> str:
    """Collapse whitespace while preserving the text content."""
    return " ".join(str(text).split())


def load_joined(experiment: dict[str, object]) -> pd.DataFrame:
    data_path = Path(experiment["data_path"])
    prediction_path = Path(experiment["prediction_path"])
    if not data_path.exists():
        raise FileNotFoundError(f"Missing processed dataset: {data_path}")
    if not prediction_path.exists():
        raise FileNotFoundError(f"Missing predictions: {prediction_path}")

    data = pd.read_parquet(data_path).copy()
    predictions = pd.read_parquet(prediction_path).copy()

    if not data["sample_id"].is_unique:
        raise ValueError(f"Duplicate sample IDs in {data_path}")
    if not predictions["sample_id"].is_unique:
        raise ValueError(f"Duplicate sample IDs in {prediction_path}")

    data_columns = ["sample_id", "text", "label", "label_name"]
    for optional in ("domain", "question"):
        if optional in data.columns:
            data_columns.append(optional)

    prediction_columns = [
        "sample_id",
        "true_label",
        "ai_probability",
        "predicted_label",
        "correct",
    ]
    joined = predictions[prediction_columns].merge(
        data[data_columns],
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )

    if len(joined) != len(predictions) or len(joined) != len(data):
        raise ValueError(
            f"Incomplete prediction/data join for {experiment['evaluation']}: "
            f"data={len(data)}, predictions={len(predictions)}, joined={len(joined)}"
        )
    if not np.array_equal(
        joined["true_label"].to_numpy(), joined["label"].to_numpy()
    ):
        raise ValueError(f"Label mismatch for {experiment['evaluation']}")

    calculated_correct = joined["true_label"] == joined["predicted_label"]
    if not np.array_equal(calculated_correct.to_numpy(), joined["correct"].to_numpy()):
        raise ValueError(f"Incorrect saved correctness flags for {experiment['evaluation']}")

    joined["evaluation"] = str(experiment["evaluation"])
    joined["model"] = str(experiment["model"])
    joined["word_count"] = joined["text"].astype(str).str.split().str.len()
    joined["review_text"] = joined["text"].map(clean_for_review)
    joined["error_type"] = np.select(
        [
            (joined["true_label"] == 0) & (joined["predicted_label"] == 1),
            (joined["true_label"] == 1) & (joined["predicted_label"] == 0),
        ],
        ["human_predicted_as_ai", "ai_predicted_as_human"],
        default="correct",
    )
    joined["wrong_class_confidence"] = np.where(
        joined["predicted_label"] == 1,
        joined["ai_probability"],
        1.0 - joined["ai_probability"],
    )
    return joined


def summarize_errors(joined: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = len(joined)
    for error_type in ("human_predicted_as_ai", "ai_predicted_as_human"):
        subset = joined.loc[joined["error_type"] == error_type]
        rows.append(
            {
                "evaluation": joined["evaluation"].iloc[0],
                "model": joined["model"].iloc[0],
                "error_type": error_type,
                "error_count": len(subset),
                "total_samples": total,
                "error_percentage_of_all_samples": 100.0 * len(subset) / total,
                "mean_word_count": subset["word_count"].mean(),
                "median_word_count": subset["word_count"].median(),
                "mean_wrong_class_confidence": subset[
                    "wrong_class_confidence"
                ].mean(),
            }
        )
    return pd.DataFrame(rows)


def select_examples(errors: pd.DataFrame, count: int = 5) -> pd.DataFrame:
    """Select the most confident errors of each direction for manual review."""
    selected = []
    for error_type in ("human_predicted_as_ai", "ai_predicted_as_human"):
        group = errors.loc[errors["error_type"] == error_type].sort_values(
            ["wrong_class_confidence", "sample_id"],
            ascending=[False, True],
        )
        selected.append(group.head(count))
    return pd.concat(selected, ignore_index=True)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = []
    examples = []

    for experiment in EXPERIMENTS:
        joined = load_joined(experiment)
        errors = joined.loc[~joined["correct"]].copy()
        expected_errors = int(
            (joined["true_label"] != joined["predicted_label"]).sum()
        )
        if len(errors) != expected_errors:
            raise ValueError("Error-count reconciliation failed.")

        evaluation_slug = str(experiment["evaluation"]).lower()
        evaluation_slug = "_".join(evaluation_slug.replace("-", " ").split())
        model = str(experiment["model"])

        errors_path = OUTPUT_DIR / f"{evaluation_slug}_{model}_all_errors.csv"
        errors.to_csv(errors_path, index=False)
        summaries.append(summarize_errors(joined))
        examples.append(select_examples(errors))

        print(f"\n{experiment['evaluation']} — {model}")
        print(f"Samples: {len(joined):,}")
        print(f"Errors: {len(errors):,}")
        print(errors["error_type"].value_counts().to_string())
        print(f"Saved all errors: {errors_path}")

    summary = pd.concat(summaries, ignore_index=True)
    example_table = pd.concat(examples, ignore_index=True)

    summary_path = OUTPUT_DIR / "error_summary.csv"
    examples_path = OUTPUT_DIR / "representative_errors.csv"
    summary.to_csv(summary_path, index=False)
    example_table.to_csv(examples_path, index=False)

    print("\nError-analysis summary")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved summary: {summary_path}")
    print(f"Saved representative examples: {examples_path}")
    print("Qualitative error-analysis preparation: COMPLETE")


if __name__ == "__main__":
    main()
