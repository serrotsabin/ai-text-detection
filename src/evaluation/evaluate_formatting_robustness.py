"""Evaluate frozen HC3 detectors after punctuation-spacing normalization.

This is a test-time robustness experiment. It does not refit vectorizers,
retune thresholds, retrain models, or alter the frozen HC3 test split.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.data.text_pipeline import Vocabulary, encode_texts
from src.evaluation.evaluator import evaluate_and_save
from src.evaluation.metrics import calculate_binary_metrics
from src.models.recurrent_classifier import RecurrentTextClassifier
from src.models.text_cnn import TextCNN
from src.models.tfidf_mlp import TfidfMLP
from src.training.train_surface_baseline import transform as surface_transform


SEED = 42
TEST_PATH = Path("data/processed/hc3_test.parquet")
SEQUENCE_DIRECTORY = Path("data/processed/sequences")
VOCABULARY_PATH = SEQUENCE_DIRECTORY / "vocabulary.json"
SUMMARY_PATH = Path("results/tables/formatting_robustness_summary.csv")
OUTPUT_ROOT = Path("results/formatting_robustness")

ORIGINAL_METRICS = {
    "surface_only": Path("results/surface_baseline/hc3_test/metrics.json"),
    "logistic_regression": Path(
        "results/logistic_regression/hc3_test/metrics.json"
    ),
    "tfidf_mlp": Path("results/tfidf_mlp/hc3_test/metrics.json"),
    "text_cnn": Path("results/text_cnn/hc3_test/metrics.json"),
    "vanilla_rnn": Path("results/vanilla_rnn/hc3_test/metrics.json"),
    "bilstm": Path("results/bilstm/hc3_test/metrics.json"),
}


def normalize_formatting(text: str) -> str:
    """Normalize targeted punctuation spacing while preserving line breaks."""
    text = re.sub(r"[ \t]+([,.;:!?%])", r"\1", str(text))
    text = re.sub(r"([\(\[\{])[ \t]+", r"\1", text)
    text = re.sub(r"[ \t]+([\)\]\}])", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text


def load_test_data() -> pd.DataFrame:
    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Missing frozen HC3 test split: {TEST_PATH}")
    data = pd.read_parquet(TEST_PATH).copy()
    required = {"sample_id", "question_id", "domain", "text", "label"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Test split is missing columns: {sorted(missing)}")
    if not data["sample_id"].is_unique:
        raise ValueError("Test sample IDs must be unique.")
    if not set(data["label"].unique()).issubset({0, 1}):
        raise ValueError("Test labels must be 0 or 1.")
    data["normalized_text"] = data["text"].astype(str).map(normalize_formatting)
    data["formatting_changed"] = data["text"] != data["normalized_text"]
    return data

def maximum_sequence_length() -> int:
    with np.load(
        SEQUENCE_DIRECTORY / "hc3_test_sequences.npz", allow_pickle=False
    ) as arrays:
        return int(arrays["input_ids"].shape[1])


def load_vocabulary() -> Vocabulary:
    if not VOCABULARY_PATH.exists():
        raise FileNotFoundError(f"Missing sequence vocabulary: {VOCABULARY_PATH}")
    with VOCABULARY_PATH.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    vocabulary = Vocabulary(tuple(str(token) for token in payload["tokens"]))
    if int(payload["pad_id"]) != vocabulary.pad_id:
        raise ValueError("Saved padding ID does not match the vocabulary.")
    if int(payload["unk_id"]) != vocabulary.unk_id:
        raise ValueError("Saved unknown-token ID does not match the vocabulary.")
    return vocabulary


def torch_probabilities(
    model: torch.nn.Module,
    input_ids: np.ndarray,
    lengths: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    model.eval()
    probabilities: list[np.ndarray] = []
    start_time = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(input_ids), batch_size):
            stop = min(start + batch_size, len(input_ids))
            ids = torch.as_tensor(
                input_ids[start:stop], dtype=torch.long, device=device
            )
            batch_lengths = torch.as_tensor(
                lengths[start:stop], dtype=torch.long, device=device
            )
            logits = model(ids, batch_lengths)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities), time.perf_counter() - start_time


def mlp_probabilities(
    model: TfidfMLP,
    features,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    model.eval()
    probabilities: list[np.ndarray] = []
    start_time = time.perf_counter()
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            stop = min(start + batch_size, features.shape[0])
            dense = features[start:stop].toarray().astype(np.float32)
            inputs = torch.from_numpy(dense).to(device)
            probabilities.append(torch.sigmoid(model(inputs)).cpu().numpy())
    return np.concatenate(probabilities), time.perf_counter() - start_time


def original_metrics(model_name: str) -> dict[str, object]:
    path = ORIGINAL_METRICS[model_name]
    if not path.exists():
        raise FileNotFoundError(f"Missing original metrics: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def verify_original_reproduction(
    model_name: str,
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    reproduced = calculate_binary_metrics(labels, probabilities, threshold)
    saved = original_metrics(model_name)
    for metric in ("macro_f1", "auroc", "accuracy"):
        if not np.isclose(
            float(reproduced[metric]),
            float(saved[metric]),
            rtol=0.0,
            atol=1e-8,
        ):
            raise RuntimeError(
                f"{model_name} original {metric} did not reproduce: "
                f"calculated={reproduced[metric]}, saved={saved[metric]}"
            )
    return reproduced


def save_and_summarize(
    *,
    model_name: str,
    data: pd.DataFrame,
    normalized_probabilities: np.ndarray,
    threshold: float,
    inference_seconds: float,
) -> dict[str, object]:
    labels = data["label"].to_numpy(dtype=np.int64)
    original = original_metrics(model_name)
    normalized = evaluate_and_save(
        y_true=labels,
        ai_probabilities=normalized_probabilities,
        metadata=data[
            ["sample_id", "question_id", "domain", "formatting_changed"]
        ],
        output_dir=OUTPUT_ROOT / model_name,
        model_name=model_name,
        dataset_name="HC3 punctuation-normalized test",
        split_name="test_formatting_normalized",
        threshold=threshold,
        seed=SEED,
        inference_seconds=inference_seconds,
        extra_run_information={
            "robustness_test": "punctuation_spacing_normalization",
            "retrained": False,
            "threshold_retuned": False,
            "changed_sample_count": int(data["formatting_changed"].sum()),
            "changed_sample_fraction": float(data["formatting_changed"].mean()),
        },
    )
    return {
        "model": model_name,
        "threshold": threshold,
        "original_macro_f1": float(original["macro_f1"]),
        "normalized_macro_f1": float(normalized["macro_f1"]),
        "macro_f1_change": float(normalized["macro_f1"])
        - float(original["macro_f1"]),
        "original_auroc": float(original["auroc"]),
        "normalized_auroc": float(normalized["auroc"]),
        "auroc_change": float(normalized["auroc"]) - float(original["auroc"]),
        "original_human_recall": float(original["human_recall"]),
        "normalized_human_recall": float(normalized["human_recall"]),
        "human_recall_change": float(normalized["human_recall"])
        - float(original["human_recall"]),
        "original_ai_recall": float(original["ai_recall"]),
        "normalized_ai_recall": float(normalized["ai_recall"]),
        "ai_recall_change": float(normalized["ai_recall"])
        - float(original["ai_recall"]),
        "normalized_errors": int(normalized["human_predicted_as_ai"])
        + int(normalized["ai_predicted_as_human"]),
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
    normalized_texts = data["normalized_text"].astype(str)

    print(f"Test samples: {len(data):,}")
    print(
        f"Formatting changed: {data['formatting_changed'].sum():,} "
        f"({data['formatting_changed'].mean():.2%})"
    )
    print(
        data.groupby("label_name")["formatting_changed"]
        .agg(["sum", "count", "mean"])
        .to_string()
    )

    summary_rows: list[dict[str, object]] = []

    print("\nEvaluating surface-only baseline")
    surface_checkpoint = joblib.load("checkpoints/surface_baseline/model.joblib")
    surface_model = surface_checkpoint["model"]
    surface_threshold = float(surface_checkpoint["threshold"])
    original_surface = surface_transform(data.assign(text=original_texts))
    normalized_surface = surface_transform(data.assign(text=normalized_texts))
    classes = list(surface_model.named_steps["classifier"].classes_)
    ai_column = classes.index(1)
    original_probabilities = surface_model.predict_proba(original_surface)[:, ai_column]
    verify_original_reproduction(
        "surface_only", labels, original_probabilities, surface_threshold
    )
    start = time.perf_counter()
    normalized_probabilities = surface_model.predict_proba(normalized_surface)[
        :, ai_column
    ]
    elapsed = time.perf_counter() - start
    summary_rows.append(
        save_and_summarize(
            model_name="surface_only",
            data=data,
            normalized_probabilities=normalized_probabilities,
            threshold=surface_threshold,
            inference_seconds=elapsed,
        )
    )

    print("\nEvaluating TF-IDF logistic regression")
    logistic_checkpoint = joblib.load(
        "checkpoints/logistic_regression/model.joblib"
    )
    logistic_vectorizer = logistic_checkpoint["vectorizer"]
    logistic_classifier = logistic_checkpoint["classifier"]
    logistic_threshold = float(logistic_checkpoint["threshold"])
    original_features = logistic_vectorizer.transform(original_texts)
    normalized_features = logistic_vectorizer.transform(normalized_texts)
    logistic_ai_column = list(logistic_classifier.classes_).index(1)
    original_probabilities = logistic_classifier.predict_proba(original_features)[
        :, logistic_ai_column
    ]
    verify_original_reproduction(
        "logistic_regression",
        labels,
        original_probabilities,
        logistic_threshold,
    )
    start = time.perf_counter()
    normalized_probabilities = logistic_classifier.predict_proba(
        normalized_features
    )[:, logistic_ai_column]
    elapsed = time.perf_counter() - start
    summary_rows.append(
        save_and_summarize(
            model_name="logistic_regression",
            data=data,
            normalized_probabilities=normalized_probabilities,
            threshold=logistic_threshold,
            inference_seconds=elapsed,
        )
    )

    print("\nEvaluating TF-IDF MLP")
    mlp_vectorizer = joblib.load("checkpoints/tfidf_mlp/vectorizer.joblib")
    mlp_checkpoint = torch.load(
        "checkpoints/tfidf_mlp/model.pt", map_location=device, weights_only=False
    )
    mlp_model = TfidfMLP(
        int(mlp_checkpoint["input_dim"]),
        int(mlp_checkpoint["hidden_dim"]),
        float(mlp_checkpoint["dropout"]),
    ).to(device)
    mlp_model.load_state_dict(mlp_checkpoint["model_state_dict"])
    mlp_threshold = float(mlp_checkpoint["threshold"])
    original_mlp_features = mlp_vectorizer.transform(original_texts)
    normalized_mlp_features = mlp_vectorizer.transform(normalized_texts)
    original_probabilities, _ = mlp_probabilities(
        mlp_model, original_mlp_features, batch_size=256, device=device
    )
    verify_original_reproduction(
        "tfidf_mlp", labels, original_probabilities, mlp_threshold
    )
    normalized_probabilities, elapsed = mlp_probabilities(
        mlp_model, normalized_mlp_features, batch_size=256, device=device
    )
    summary_rows.append(
        save_and_summarize(
            model_name="tfidf_mlp",
            data=data,
            normalized_probabilities=normalized_probabilities,
            threshold=mlp_threshold,
            inference_seconds=elapsed,
        )
    )

    vocabulary = load_vocabulary()
    max_length = maximum_sequence_length()
    original_ids, original_lengths, _ = encode_texts(
        original_texts,
        vocabulary,
        max_length=max_length,
        lowercase=True,
    )
    normalized_ids, normalized_lengths, _ = encode_texts(
        normalized_texts,
        vocabulary,
        max_length=max_length,
        lowercase=True,
    )

    print("\nEvaluating TextCNN")
    cnn_checkpoint = torch.load(
        "checkpoints/text_cnn/model.pt", map_location=device, weights_only=False
    )
    cnn_model = TextCNN(
        vocabulary_size=int(cnn_checkpoint["vocabulary_size"]),
        embedding_dim=int(cnn_checkpoint["embedding_dim"]),
        filter_count=int(cnn_checkpoint["filter_count"]),
        kernel_sizes=list(cnn_checkpoint["kernel_sizes"]),
        dropout=float(cnn_checkpoint["dropout"]),
    ).to(device)
    cnn_model.load_state_dict(cnn_checkpoint["model_state_dict"])
    cnn_threshold = float(cnn_checkpoint["threshold"])
    original_probabilities, _ = torch_probabilities(
        cnn_model,
        original_ids,
        original_lengths,
        batch_size=128,
        device=device,
    )
    verify_original_reproduction(
        "text_cnn", labels, original_probabilities, cnn_threshold
    )
    normalized_probabilities, elapsed = torch_probabilities(
        cnn_model,
        normalized_ids,
        normalized_lengths,
        batch_size=128,
        device=device,
    )
    summary_rows.append(
        save_and_summarize(
            model_name="text_cnn",
            data=data,
            normalized_probabilities=normalized_probabilities,
            threshold=cnn_threshold,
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
        normalized_probabilities, elapsed = torch_probabilities(
            model,
            normalized_ids,
            normalized_lengths,
            batch_size=128,
            device=device,
        )
        summary_rows.append(
            save_and_summarize(
                model_name=model_name,
                data=data,
                normalized_probabilities=normalized_probabilities,
                threshold=threshold,
                inference_seconds=elapsed,
            )
        )

    summary = pd.DataFrame(summary_rows)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False)

    print("\nFormatting robustness summary")
    print(
        summary[
            [
                "model",
                "original_macro_f1",
                "normalized_macro_f1",
                "macro_f1_change",
                "original_auroc",
                "normalized_auroc",
                "normalized_errors",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )
    print(f"\nSaved summary: {SUMMARY_PATH}")
    print("Formatting-normalization robustness evaluation: COMPLETE")


if __name__ == "__main__":
    main()
