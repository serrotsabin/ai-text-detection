"""Evaluate frozen HC3 detectors under broader deterministic perturbations.

Two test-time transformations are evaluated without retraining, feature
refitting, or threshold retuning:

1. removal of ASCII punctuation;
2. adjacent-letter swaps in 5% of eligible words.
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.data.text_pipeline import encode_texts
from src.evaluation.evaluator import evaluate_and_save
from src.evaluation.evaluate_formatting_robustness import (
    load_test_data,
    load_vocabulary,
    maximum_sequence_length,
    mlp_probabilities,
    original_metrics,
    torch_probabilities,
    verify_original_reproduction,
)
from src.evaluation.text_perturbations import (
    inject_adjacent_swap_typos,
    remove_punctuation,
)
from src.models.recurrent_classifier import RecurrentTextClassifier
from src.models.text_cnn import TextCNN
from src.models.tfidf_mlp import TfidfMLP
from src.training.train_surface_baseline import transform as surface_transform


SEED = 42
TYPO_WORD_FRACTION = 0.05
OUTPUT_ROOT = Path("results/content_robustness")
SUMMARY_PATH = Path("results/tables/content_robustness_summary.csv")
AUDIT_PATH = Path("results/tables/content_robustness_transformation_audit.csv")


def prepare_variants(data: pd.DataFrame) -> dict[str, pd.Series]:
    original = data["text"].astype(str)
    punctuation_removed = original.map(remove_punctuation)
    typo_swap_5pct = pd.Series(
        [
            inject_adjacent_swap_typos(
                text,
                sample_id=sample_id,
                seed=SEED,
                word_fraction=TYPO_WORD_FRACTION,
            )
            for sample_id, text in zip(data["sample_id"], original)
        ],
        index=data.index,
        dtype="string",
    )
    return {
        "punctuation_removed": punctuation_removed,
        "typo_swap_5pct": typo_swap_5pct,
    }


def save_transformation_audit(
    data: pd.DataFrame,
    variants: dict[str, pd.Series],
) -> None:
    original = data["text"].astype(str)
    rows: list[dict[str, object]] = []
    for transformation, texts in variants.items():
        changed = original != texts.astype(str)
        for label_name, group_indices in data.groupby("label_name").groups.items():
            class_changed = changed.loc[group_indices]
            rows.append(
                {
                    "transformation": transformation,
                    "label_name": label_name,
                    "sample_count": len(group_indices),
                    "changed_count": int(class_changed.sum()),
                    "changed_fraction": float(class_changed.mean()),
                    "seed": SEED,
                    "typo_word_fraction": (
                        TYPO_WORD_FRACTION
                        if transformation == "typo_swap_5pct"
                        else np.nan
                    ),
                }
            )
    audit = pd.DataFrame(rows)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(AUDIT_PATH, index=False)
    print("\nTransformation audit")
    print(audit.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved audit: {AUDIT_PATH}")


def summarize_and_save(
    *,
    model_name: str,
    transformation: str,
    data: pd.DataFrame,
    transformed_texts: pd.Series,
    original_probabilities: np.ndarray,
    transformed_probabilities: np.ndarray,
    threshold: float,
    inference_seconds: float,
) -> dict[str, object]:
    labels = data["label"].to_numpy(dtype=np.int64)
    changed = data["text"].astype(str) != transformed_texts.astype(str)
    original_predictions = (original_probabilities >= threshold).astype(np.int64)
    transformed_predictions = (
        transformed_probabilities >= threshold
    ).astype(np.int64)
    prediction_flips = original_predictions != transformed_predictions
    saved_original = original_metrics(model_name)

    metadata = data[["sample_id", "question_id", "domain"]].copy()
    metadata["perturbation_changed"] = changed.to_numpy()
    metadata["prediction_flipped"] = prediction_flips

    perturbed = evaluate_and_save(
        y_true=labels,
        ai_probabilities=transformed_probabilities,
        metadata=metadata,
        output_dir=OUTPUT_ROOT / transformation / model_name,
        model_name=model_name,
        dataset_name=f"HC3 test — {transformation}",
        split_name=f"test_{transformation}",
        threshold=threshold,
        seed=SEED,
        inference_seconds=inference_seconds,
        extra_run_information={
            "robustness_test": transformation,
            "retrained": False,
            "features_refit": False,
            "threshold_retuned": False,
            "changed_sample_count": int(changed.sum()),
            "changed_sample_fraction": float(changed.mean()),
            "prediction_flip_count": int(prediction_flips.sum()),
            "typo_word_fraction": (
                TYPO_WORD_FRACTION
                if transformation == "typo_swap_5pct"
                else None
            ),
        },
    )
    return {
        "transformation": transformation,
        "model": model_name,
        "threshold": threshold,
        "changed_sample_count": int(changed.sum()),
        "changed_sample_fraction": float(changed.mean()),
        "prediction_flip_count": int(prediction_flips.sum()),
        "original_macro_f1": float(saved_original["macro_f1"]),
        "perturbed_macro_f1": float(perturbed["macro_f1"]),
        "macro_f1_change": float(perturbed["macro_f1"])
        - float(saved_original["macro_f1"]),
        "original_auroc": float(saved_original["auroc"]),
        "perturbed_auroc": float(perturbed["auroc"]),
        "auroc_change": float(perturbed["auroc"])
        - float(saved_original["auroc"]),
        "original_human_recall": float(saved_original["human_recall"]),
        "perturbed_human_recall": float(perturbed["human_recall"]),
        "human_recall_change": float(perturbed["human_recall"])
        - float(saved_original["human_recall"]),
        "original_ai_recall": float(saved_original["ai_recall"]),
        "perturbed_ai_recall": float(perturbed["ai_recall"]),
        "ai_recall_change": float(perturbed["ai_recall"])
        - float(saved_original["ai_recall"]),
        "perturbed_error_count": int(perturbed["human_predicted_as_ai"])
        + int(perturbed["ai_predicted_as_human"]),
        "inference_seconds": inference_seconds,
    }


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    data = load_test_data()
    labels = data["label"].to_numpy(dtype=np.int64)
    original_texts = data["text"].astype(str)
    variants = prepare_variants(data)
    print(f"Frozen HC3 test samples: {len(data):,}")
    print("Protocol: no retraining, feature refitting, or threshold retuning")
    save_transformation_audit(data, variants)
    summary_rows: list[dict[str, object]] = []

    print("\nEvaluating surface-only baseline")
    checkpoint = joblib.load("checkpoints/surface_baseline/model.joblib")
    model = checkpoint["model"]
    threshold = float(checkpoint["threshold"])
    ai_column = list(model.named_steps["classifier"].classes_).index(1)
    original_features = surface_transform(data.assign(text=original_texts))
    original_probabilities = model.predict_proba(original_features)[:, ai_column]
    verify_original_reproduction(
        "surface_only", labels, original_probabilities, threshold
    )
    for transformation, texts in variants.items():
        features = surface_transform(data.assign(text=texts))
        start = time.perf_counter()
        probabilities = model.predict_proba(features)[:, ai_column]
        elapsed = time.perf_counter() - start
        summary_rows.append(
            summarize_and_save(
                model_name="surface_only",
                transformation=transformation,
                data=data,
                transformed_texts=texts,
                original_probabilities=original_probabilities,
                transformed_probabilities=probabilities,
                threshold=threshold,
                inference_seconds=elapsed,
            )
        )

    print("\nEvaluating TF-IDF logistic regression")
    checkpoint = joblib.load("checkpoints/logistic_regression/model.joblib")
    vectorizer = checkpoint["vectorizer"]
    classifier = checkpoint["classifier"]
    threshold = float(checkpoint["threshold"])
    ai_column = list(classifier.classes_).index(1)
    original_features = vectorizer.transform(original_texts)
    original_probabilities = classifier.predict_proba(original_features)[:, ai_column]
    verify_original_reproduction(
        "logistic_regression", labels, original_probabilities, threshold
    )
    for transformation, texts in variants.items():
        features = vectorizer.transform(texts)
        start = time.perf_counter()
        probabilities = classifier.predict_proba(features)[:, ai_column]
        elapsed = time.perf_counter() - start
        summary_rows.append(
            summarize_and_save(
                model_name="logistic_regression",
                transformation=transformation,
                data=data,
                transformed_texts=texts,
                original_probabilities=original_probabilities,
                transformed_probabilities=probabilities,
                threshold=threshold,
                inference_seconds=elapsed,
            )
        )

    print("\nEvaluating TF-IDF MLP")
    vectorizer = joblib.load("checkpoints/tfidf_mlp/vectorizer.joblib")
    checkpoint = torch.load(
        "checkpoints/tfidf_mlp/model.pt", map_location=device, weights_only=False
    )
    model = TfidfMLP(
        int(checkpoint["input_dim"]),
        int(checkpoint["hidden_dim"]),
        float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    threshold = float(checkpoint["threshold"])
    original_features = vectorizer.transform(original_texts)
    original_probabilities, _ = mlp_probabilities(
        model, original_features, batch_size=256, device=device
    )
    verify_original_reproduction(
        "tfidf_mlp", labels, original_probabilities, threshold
    )
    for transformation, texts in variants.items():
        features = vectorizer.transform(texts)
        probabilities, elapsed = mlp_probabilities(
            model, features, batch_size=256, device=device
        )
        summary_rows.append(
            summarize_and_save(
                model_name="tfidf_mlp",
                transformation=transformation,
                data=data,
                transformed_texts=texts,
                original_probabilities=original_probabilities,
                transformed_probabilities=probabilities,
                threshold=threshold,
                inference_seconds=elapsed,
            )
        )

    vocabulary = load_vocabulary()
    max_length = maximum_sequence_length()
    original_ids, original_lengths, _ = encode_texts(
        original_texts, vocabulary, max_length=max_length, lowercase=True
    )
    encoded_variants = {
        transformation: encode_texts(
            texts, vocabulary, max_length=max_length, lowercase=True
        )[:2]
        for transformation, texts in variants.items()
    }

    print("\nEvaluating TextCNN")
    checkpoint = torch.load(
        "checkpoints/text_cnn/model.pt", map_location=device, weights_only=False
    )
    model = TextCNN(
        vocabulary_size=int(checkpoint["vocabulary_size"]),
        embedding_dim=int(checkpoint["embedding_dim"]),
        filter_count=int(checkpoint["filter_count"]),
        kernel_sizes=list(checkpoint["kernel_sizes"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    threshold = float(checkpoint["threshold"])
    original_probabilities, _ = torch_probabilities(
        model, original_ids, original_lengths, batch_size=128, device=device
    )
    verify_original_reproduction(
        "text_cnn", labels, original_probabilities, threshold
    )
    for transformation, texts in variants.items():
        ids, lengths = encoded_variants[transformation]
        probabilities, elapsed = torch_probabilities(
            model, ids, lengths, batch_size=128, device=device
        )
        summary_rows.append(
            summarize_and_save(
                model_name="text_cnn",
                transformation=transformation,
                data=data,
                transformed_texts=texts,
                original_probabilities=original_probabilities,
                transformed_probabilities=probabilities,
                threshold=threshold,
                inference_seconds=elapsed,
            )
        )

    for model_name, checkpoint_path in (
        ("vanilla_rnn", "checkpoints/vanilla_rnn/model.pt"),
        ("bilstm", "checkpoints/bilstm/model.pt"),
    ):
        print(f"\nEvaluating {model_name}")
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        model = RecurrentTextClassifier(
            vocabulary_size=int(checkpoint["vocabulary_size"]),
            embedding_dim=int(checkpoint["embedding_dim"]),
            hidden_dim=int(checkpoint["hidden_dim"]),
            cell_type=str(checkpoint["cell_type"]),
            bidirectional=bool(checkpoint["bidirectional"]),
            dropout=float(checkpoint["dropout"]),
        ).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        threshold = float(checkpoint["threshold"])
        original_probabilities, _ = torch_probabilities(
            model,
            original_ids,
            original_lengths,
            batch_size=128,
            device=device,
        )
        verify_original_reproduction(
            model_name, labels, original_probabilities, threshold
        )
        for transformation, texts in variants.items():
            ids, lengths = encoded_variants[transformation]
            probabilities, elapsed = torch_probabilities(
                model, ids, lengths, batch_size=128, device=device
            )
            summary_rows.append(
                summarize_and_save(
                    model_name=model_name,
                    transformation=transformation,
                    data=data,
                    transformed_texts=texts,
                    original_probabilities=original_probabilities,
                    transformed_probabilities=probabilities,
                    threshold=threshold,
                    inference_seconds=elapsed,
                )
            )

    summary = pd.DataFrame(summary_rows).sort_values(
        ["transformation", "perturbed_macro_f1"],
        ascending=[True, False],
        ignore_index=True,
    )
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False)
    print("\nContent robustness summary")
    columns = [
        "transformation",
        "model",
        "original_macro_f1",
        "perturbed_macro_f1",
        "macro_f1_change",
        "perturbed_auroc",
        "prediction_flip_count",
        "perturbed_error_count",
    ]
    print(
        summary[columns].to_string(
            index=False, float_format=lambda value: f"{value:.4f}"
        )
    )
    print(f"\nSaved summary: {SUMMARY_PATH}")
    print("Broader content robustness evaluation: COMPLETE")


if __name__ == "__main__":
    main()
