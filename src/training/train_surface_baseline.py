"""Train a surface-feature Logistic Regression baseline on frozen HC3 splits.

This diagnostic intentionally uses no TF-IDF vocabulary, token IDs, embeddings,
or pretrained representations. It measures how much HC3 can be separated using
length, casing, whitespace, and punctuation statistics alone.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation.evaluator import evaluate_and_save
from src.evaluation.metrics import (
    calculate_binary_metrics,
    select_threshold_by_macro_f1,
)


SEED = 42
SPLIT_HASH = "e8872cc801c6c87c42e6c643d6002740e5fb209136dc9712ab12436d77537d5e"

DATA_PATHS = {
    "train": Path("data/processed/hc3_train.parquet"),
    "validation": Path("data/processed/hc3_validation.parquet"),
    "test": Path("data/processed/hc3_test.parquet"),
}

FEATURE_NAMES = [
    "character_count",
    "word_count",
    "sentence_count",
    "paragraph_count",
    "average_word_length",
    "word_length_std",
    "unique_word_ratio",
    "uppercase_letter_ratio",
    "digit_character_ratio",
    "whitespace_ratio",
    "newline_count",
    "period_count",
    "comma_count",
    "question_mark_count",
    "exclamation_mark_count",
    "semicolon_count",
    "colon_count",
    "quote_count",
    "parenthesis_count",
    "hyphen_count",
]


def load_split(split_name: str) -> pd.DataFrame:
    path = DATA_PATHS[split_name]
    if not path.exists():
        raise FileNotFoundError(f"Missing frozen split: {path}")

    frame = pd.read_parquet(path)
    required = {"sample_id", "question_id", "domain", "text", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if "split" in frame.columns and not frame["split"].eq(split_name).all():
        raise ValueError(f"{path} contains rows outside the {split_name} split.")
    if frame["text"].isna().any() or frame["text"].str.strip().eq("").any():
        raise ValueError(f"{path} contains missing or empty text.")
    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError(f"{path} contains labels outside {{0, 1}}.")
    return frame


def extract_surface_features(text: str) -> np.ndarray:
    characters = len(text)
    words = re.findall(r"\b\w+\b", text, flags=re.UNICODE)
    word_lengths = np.asarray([len(word) for word in words], dtype=np.float64)
    word_count = len(words)

    alpha_count = sum(character.isalpha() for character in text)
    uppercase_count = sum(character.isupper() for character in text)
    digit_count = sum(character.isdigit() for character in text)
    whitespace_count = sum(character.isspace() for character in text)

    normalized_words = [word.casefold() for word in words]
    unique_word_ratio = (
        len(set(normalized_words)) / word_count if word_count else 0.0
    )
    sentence_count = len(re.findall(r"[.!?]+", text))
    paragraph_count = len([part for part in re.split(r"\n\s*\n", text) if part.strip()])

    return np.asarray(
        [
            characters,
            word_count,
            sentence_count,
            paragraph_count,
            float(word_lengths.mean()) if word_count else 0.0,
            float(word_lengths.std()) if word_count else 0.0,
            unique_word_ratio,
            uppercase_count / alpha_count if alpha_count else 0.0,
            digit_count / characters if characters else 0.0,
            whitespace_count / characters if characters else 0.0,
            text.count("\n"),
            text.count("."),
            text.count(","),
            text.count("?"),
            text.count("!"),
            text.count(";"),
            text.count(":"),
            text.count('"') + text.count("'"),
            text.count("(") + text.count(")"),
            text.count("-") + text.count("–") + text.count("—"),
        ],
        dtype=np.float64,
    )


def transform(frame: pd.DataFrame) -> np.ndarray:
    features = np.vstack(
        [extract_surface_features(text) for text in frame["text"].astype(str)]
    )
    if features.shape != (len(frame), len(FEATURE_NAMES)):
        raise RuntimeError("Unexpected surface-feature matrix shape.")
    if not np.isfinite(features).all():
        raise RuntimeError("Surface features contain non-finite values.")
    return features


def ai_probabilities(model: Pipeline, features: np.ndarray) -> np.ndarray:
    classifier = model.named_steps["classifier"]
    classes = list(classifier.classes_)
    return model.predict_proba(features)[:, classes.index(1)]


def main() -> None:
    print("Loading frozen HC3 splits")
    train = load_split("train")
    validation = load_split("validation")
    test = load_split("test")
    print(
        f"Samples — train: {len(train):,}, validation: {len(validation):,}, "
        f"test: {len(test):,}"
    )

    print("Extracting surface features")
    feature_start = time.perf_counter()
    train_x = transform(train)
    validation_x = transform(validation)
    test_x = transform(test)
    feature_seconds = time.perf_counter() - feature_start
    print(f"Features: {len(FEATURE_NAMES)}")
    print(f"Feature extraction time: {feature_seconds:.2f} seconds")

    threshold_grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    tuning_rows: list[dict[str, float | str | int]] = []
    best: dict[str, object] | None = None

    for c_value in [0.01, 0.1, 1.0, 10.0, 100.0]:
        for class_weight in [None, "balanced"]:
            display_weight = "none" if class_weight is None else class_weight
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(
                            C=c_value,
                            class_weight=class_weight,
                            solver="liblinear",
                            max_iter=2_000,
                            random_state=SEED,
                        ),
                    ),
                ]
            )

            fit_start = time.perf_counter()
            model.fit(train_x, train["label"].to_numpy())
            fit_seconds = time.perf_counter() - fit_start

            validation_start = time.perf_counter()
            validation_probabilities = ai_probabilities(model, validation_x)
            validation_inference_seconds = time.perf_counter() - validation_start

            threshold, macro_f1 = select_threshold_by_macro_f1(
                validation["label"].to_numpy(),
                validation_probabilities,
                threshold_grid,
            )
            metrics = calculate_binary_metrics(
                validation["label"].to_numpy(),
                validation_probabilities,
                threshold,
            )
            print(
                f"C={c_value:<6} class_weight={display_weight:<8} "
                f"val Macro F1={macro_f1:.4f}, AUROC={metrics['auroc']:.4f}, "
                f"threshold={threshold:.2f}"
            )

            tuning_rows.append(
                {
                    "C": c_value,
                    "class_weight": display_weight,
                    "threshold": threshold,
                    "validation_macro_f1": macro_f1,
                    "validation_auroc": metrics["auroc"],
                    "validation_human_recall": metrics["human_recall"],
                    "validation_ai_recall": metrics["ai_recall"],
                    "fit_seconds": fit_seconds,
                    "validation_inference_seconds": validation_inference_seconds,
                }
            )

            ranking = (
                macro_f1,
                float(metrics["auroc"]),
                -abs(threshold - 0.5),
                -c_value,
            )
            if best is None or ranking > best["ranking"]:
                best = {
                    "ranking": ranking,
                    "model": model,
                    "C": c_value,
                    "class_weight": display_weight,
                    "threshold": threshold,
                    "validation_probabilities": validation_probabilities,
                    "fit_seconds": fit_seconds,
                    "validation_inference_seconds": validation_inference_seconds,
                }

    if best is None:
        raise RuntimeError("No model configuration was trained.")

    selected_model = best["model"]
    selected_threshold = float(best["threshold"])
    training_seconds = feature_seconds + float(best["fit_seconds"])
    classifier = selected_model.named_steps["classifier"]
    parameter_count = int(classifier.coef_.size + classifier.intercept_.size)
    common = {
        "C": best["C"],
        "class_weight": best["class_weight"],
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "uses_text_vocabulary": False,
        "split_manifest_sha256": SPLIT_HASH,
    }

    print("\nSelected configuration")
    print(f"C: {best['C']}")
    print(f"class_weight: {best['class_weight']}")
    print(f"threshold: {selected_threshold:.2f}")

    evaluate_and_save(
        y_true=validation["label"].to_numpy(),
        ai_probabilities=best["validation_probabilities"],
        metadata=validation,
        output_dir="results/surface_baseline/hc3_validation",
        model_name="surface_feature_logistic_regression",
        dataset_name="HC3",
        split_name="validation",
        threshold=selected_threshold,
        seed=SEED,
        training_seconds=training_seconds,
        inference_seconds=best["validation_inference_seconds"],
        parameter_count=parameter_count,
        extra_run_information=common,
    )

    test_start = time.perf_counter()
    test_probabilities = ai_probabilities(selected_model, test_x)
    test_inference_seconds = time.perf_counter() - test_start
    test_result = evaluate_and_save(
        y_true=test["label"].to_numpy(),
        ai_probabilities=test_probabilities,
        metadata=test,
        output_dir="results/surface_baseline/hc3_test",
        model_name="surface_feature_logistic_regression",
        dataset_name="HC3",
        split_name="test",
        threshold=selected_threshold,
        seed=SEED,
        training_seconds=training_seconds,
        inference_seconds=test_inference_seconds,
        parameter_count=parameter_count,
        extra_run_information=common,
    )

    tuning_path = Path("results/tables/surface_baseline_tuning.csv")
    tuning_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tuning_rows).sort_values(
        ["validation_macro_f1", "validation_auroc"], ascending=False
    ).to_csv(tuning_path, index=False)

    coefficients = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "standardized_coefficient": classifier.coef_.ravel(),
        }
    )
    coefficients["absolute_coefficient"] = coefficients[
        "standardized_coefficient"
    ].abs()
    coefficient_path = Path("results/tables/surface_baseline_coefficients.csv")
    coefficients.sort_values("absolute_coefficient", ascending=False).to_csv(
        coefficient_path, index=False
    )

    checkpoint_path = Path("checkpoints/surface_baseline/model.joblib")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": selected_model,
            "threshold": selected_threshold,
            "feature_names": FEATURE_NAMES,
            "split_manifest_sha256": SPLIT_HASH,
        },
        checkpoint_path,
    )

    print(f"Saved tuning table: {tuning_path}")
    print(f"Saved coefficient table: {coefficient_path}")
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Final test Macro F1: {test_result['macro_f1']:.4f}")
    print(f"Final test AUROC: {test_result['auroc']:.4f}")
    print("Surface-feature baseline: COMPLETE")


if __name__ == "__main__":
    main()
