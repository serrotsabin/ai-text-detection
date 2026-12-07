"""Train and evaluate the TF-IDF + Logistic Regression baseline."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.evaluation.evaluator import evaluate_and_save
from src.evaluation.metrics import (
    calculate_binary_metrics,
    select_threshold_by_macro_f1,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/logistic_regression.yaml"),
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML mapping.")
    return config


def load_split(path: str | Path, expected_split: str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset split not found: {path}")
    frame = pd.read_parquet(path)
    required = {"sample_id", "question_id", "domain", "text", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if "split" in frame.columns and not frame["split"].eq(expected_split).all():
        raise ValueError(f"{path} contains rows outside the {expected_split} split.")
    if frame["text"].isna().any() or frame["text"].str.strip().eq("").any():
        raise ValueError(f"{path} contains missing or empty text.")
    if not set(frame["label"].unique()).issubset({0, 1}):
        raise ValueError(f"{path} contains labels outside {{0, 1}}.")
    return frame


def positive_class_probabilities(
    model: LogisticRegression, features: Any
) -> np.ndarray:
    classes = list(model.classes_)
    if 1 not in classes:
        raise RuntimeError("Trained classifier does not contain the AI class (1).")
    return model.predict_proba(features)[:, classes.index(1)]


def build_threshold_grid(config: dict[str, Any]) -> np.ndarray:
    threshold_config = config["threshold"]
    start = float(threshold_config["start"])
    stop = float(threshold_config["stop"])
    step = float(threshold_config["step"])
    if step <= 0:
        raise ValueError("Threshold step must be positive.")
    return np.round(np.arange(start, stop + step / 2.0, step), 10)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config["seed"])

    print("Loading frozen HC3 splits")
    train = load_split(config["data"]["train_path"], "train")
    validation = load_split(config["data"]["validation_path"], "validation")
    test = load_split(config["data"]["test_path"], "test")
    print(
        f"Samples — train: {len(train):,}, validation: {len(validation):,}, "
        f"test: {len(test):,}"
    )

    tfidf_config = config["tfidf"]
    vectorizer = TfidfVectorizer(
        lowercase=bool(tfidf_config["lowercase"]),
        strip_accents=tfidf_config["strip_accents"],
        ngram_range=tuple(tfidf_config["ngram_range"]),
        min_df=tfidf_config["min_df"],
        max_df=tfidf_config["max_df"],
        max_features=tfidf_config["max_features"],
        sublinear_tf=bool(tfidf_config["sublinear_tf"]),
        dtype=np.float32,
    )

    print("Fitting TF-IDF on training text only")
    vectorizer_start = time.perf_counter()
    train_features = vectorizer.fit_transform(train["text"])
    vectorizer_seconds = time.perf_counter() - vectorizer_start
    validation_features = vectorizer.transform(validation["text"])
    test_features = vectorizer.transform(test["text"])
    feature_count = len(vectorizer.vocabulary_)
    print(f"TF-IDF features: {feature_count:,}")
    print(f"TF-IDF fit time: {vectorizer_seconds:.2f} seconds")

    threshold_grid = build_threshold_grid(config)
    model_config = config["model"]
    tuning_rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    for c_value in model_config["c_values"]:
        for class_weight in model_config["class_weights"]:
            display_weight = "none" if class_weight is None else str(class_weight)
            print(f"Training C={c_value}, class_weight={display_weight}")
            model = LogisticRegression(
                C=float(c_value),
                class_weight=class_weight,
                solver=str(model_config["solver"]),
                max_iter=int(model_config["max_iter"]),
                random_state=seed,
            )

            fit_start = time.perf_counter()
            model.fit(train_features, train["label"].to_numpy())
            fit_seconds = time.perf_counter() - fit_start

            inference_start = time.perf_counter()
            validation_probabilities = positive_class_probabilities(
                model, validation_features
            )
            validation_inference_seconds = time.perf_counter() - inference_start

            threshold, threshold_macro_f1 = select_threshold_by_macro_f1(
                validation["label"].to_numpy(),
                validation_probabilities,
                candidate_thresholds=threshold_grid,
            )
            validation_metrics = calculate_binary_metrics(
                validation["label"].to_numpy(),
                validation_probabilities,
                threshold,
            )

            row = {
                "C": float(c_value),
                "class_weight": display_weight,
                "threshold": threshold,
                "validation_macro_f1": threshold_macro_f1,
                "validation_auroc": validation_metrics["auroc"],
                "validation_human_recall": validation_metrics["human_recall"],
                "validation_ai_recall": validation_metrics["ai_recall"],
                "fit_seconds": fit_seconds,
                "validation_inference_seconds": validation_inference_seconds,
                "iterations": int(model.n_iter_.max()),
            }
            tuning_rows.append(row)
            print(
                f"  validation Macro F1={threshold_macro_f1:.4f}, "
                f"AUROC={validation_metrics['auroc']:.4f}, "
                f"threshold={threshold:.2f}"
            )

            ranking = (
                threshold_macro_f1,
                float(validation_metrics["auroc"]),
                -abs(threshold - 0.5),
                -float(c_value),
            )
            if best is None or ranking > best["ranking"]:
                best = {
                    "ranking": ranking,
                    "model": model,
                    "C": float(c_value),
                    "class_weight": class_weight,
                    "display_weight": display_weight,
                    "threshold": threshold,
                    "validation_probabilities": validation_probabilities,
                    "fit_seconds": fit_seconds,
                    "validation_inference_seconds": validation_inference_seconds,
                }

    if best is None:
        raise RuntimeError("No Logistic Regression configuration was trained.")

    output_config = config["output"]
    tuning_path = Path(output_config["tuning_table_path"])
    tuning_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tuning_rows).sort_values(
        ["validation_macro_f1", "validation_auroc"], ascending=False
    ).to_csv(tuning_path, index=False)

    selected_model: LogisticRegression = best["model"]
    selected_threshold = float(best["threshold"])
    training_seconds = vectorizer_seconds + float(best["fit_seconds"])
    parameter_count = int(selected_model.coef_.size + selected_model.intercept_.size)

    print("\nSelected configuration")
    print(f"C: {best['C']}")
    print(f"class_weight: {best['display_weight']}")
    print(f"threshold: {selected_threshold:.2f}")

    common_information = {
        "C": best["C"],
        "class_weight": best["display_weight"],
        "tfidf_feature_count": feature_count,
        "ngram_range": list(tfidf_config["ngram_range"]),
        "split_manifest_sha256": (
            "e8872cc801c6c87c42e6c643d6002740e5fb209136dc9712ab12436d77537d5e"
        ),
    }

    evaluate_and_save(
        y_true=validation["label"].to_numpy(),
        ai_probabilities=best["validation_probabilities"],
        metadata=validation,
        output_dir=output_config["validation_dir"],
        model_name="tfidf_logistic_regression",
        dataset_name="HC3",
        split_name="validation",
        threshold=selected_threshold,
        seed=seed,
        training_seconds=training_seconds,
        inference_seconds=best["validation_inference_seconds"],
        parameter_count=parameter_count,
        extra_run_information=common_information,
    )

    test_inference_start = time.perf_counter()
    test_probabilities = positive_class_probabilities(selected_model, test_features)
    test_inference_seconds = time.perf_counter() - test_inference_start
    test_result = evaluate_and_save(
        y_true=test["label"].to_numpy(),
        ai_probabilities=test_probabilities,
        metadata=test,
        output_dir=output_config["test_dir"],
        model_name="tfidf_logistic_regression",
        dataset_name="HC3",
        split_name="test",
        threshold=selected_threshold,
        seed=seed,
        training_seconds=training_seconds,
        inference_seconds=test_inference_seconds,
        parameter_count=parameter_count,
        extra_run_information=common_information,
    )

    checkpoint_path = Path(output_config["checkpoint_path"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classifier": selected_model,
            "threshold": selected_threshold,
            "config": config,
            "split_manifest_sha256": common_information["split_manifest_sha256"],
        },
        checkpoint_path,
    )

    print(f"Saved tuning table: {tuning_path}")
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Final test Macro F1: {test_result['macro_f1']:.4f}")
    print(f"Final test AUROC: {test_result['auroc']:.4f}")
    print("TF-IDF + Logistic Regression training: COMPLETE")


if __name__ == "__main__":
    main()
