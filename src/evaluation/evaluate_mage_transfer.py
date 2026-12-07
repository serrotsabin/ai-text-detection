"""Evaluate frozen HC3 detectors on the official MAGE OOD GPT test set.

No model retraining, feature refitting, or threshold retuning is performed.
Expected project labels: 0=human and 1=AI.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.data.text_pipeline import Vocabulary, encode_texts
from src.evaluation.evaluator import evaluate_and_save
from src.models.recurrent_classifier import RecurrentTextClassifier
from src.models.text_cnn import TextCNN
from src.models.tfidf_mlp import TfidfMLP
from src.training.train_surface_baseline import transform as surface_transform

SEED = 42
MAGE_PATH = Path("data/processed/mage_ood_gpt_test.parquet")
SEQUENCE_DIR = Path("data/processed/sequences")
OUTPUT_ROOT = Path("results/mage_transfer")
SUMMARY_PATH = Path("results/tables/mage_transfer_summary.csv")


def load_data() -> pd.DataFrame:
    if not MAGE_PATH.exists():
        raise FileNotFoundError(f"Missing processed MAGE data: {MAGE_PATH}")
    data = pd.read_parquet(MAGE_PATH).copy()
    required = {"sample_id", "text", "label", "label_name", "dataset",
                "evaluation_set", "split"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"MAGE data is missing columns: {sorted(missing)}")
    if not data["sample_id"].is_unique:
        raise ValueError("MAGE sample IDs are not unique.")
    if data["text"].isna().any() or data["text"].astype(str).str.strip().eq("").any():
        raise ValueError("MAGE contains missing or empty text.")
    if set(data["label"].unique()) != {0, 1}:
        raise ValueError("MAGE project labels must be exactly {0, 1}.")
    return data


def load_vocabulary() -> Vocabulary:
    path = SEQUENCE_DIR / "vocabulary.json"
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    vocabulary = Vocabulary(tuple(str(token) for token in payload["tokens"]))
    if vocabulary.pad_id != int(payload["pad_id"]):
        raise ValueError("Vocabulary PAD ID mismatch.")
    if vocabulary.unk_id != int(payload["unk_id"]):
        raise ValueError("Vocabulary UNK ID mismatch.")
    return vocabulary


def maximum_length() -> int:
    with np.load(SEQUENCE_DIR / "hc3_test_sequences.npz", allow_pickle=False) as data:
        return int(data["input_ids"].shape[1])


def sequence_probabilities(model, ids, lengths, device, batch_size=128):
    model.eval()
    output = []
    start_time = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            stop = min(start + batch_size, len(ids))
            batch_ids = torch.as_tensor(ids[start:stop], dtype=torch.long, device=device)
            batch_lengths = torch.as_tensor(
                lengths[start:stop], dtype=torch.long, device=device
            )
            output.append(torch.sigmoid(model(batch_ids, batch_lengths)).cpu().numpy())
    return np.concatenate(output), time.perf_counter() - start_time


def mlp_probabilities(model, features, device, batch_size=256):
    model.eval()
    output = []
    start_time = time.perf_counter()
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            stop = min(start + batch_size, features.shape[0])
            inputs = torch.from_numpy(
                features[start:stop].toarray().astype(np.float32)
            ).to(device)
            output.append(torch.sigmoid(model(inputs)).cpu().numpy())
    return np.concatenate(output), time.perf_counter() - start_time


def save_result(name, data, probabilities, threshold, elapsed):
    metrics = evaluate_and_save(
        y_true=data["label"].to_numpy(dtype=np.int64),
        ai_probabilities=probabilities,
        metadata=data[["sample_id", "label_name", "dataset", "evaluation_set", "split"]],
        output_dir=OUTPUT_ROOT / name,
        model_name=name,
        dataset_name="MAGE unseen-domain/unseen-generator GPT-4",
        split_name="external_test",
        threshold=threshold,
        seed=SEED,
        inference_seconds=elapsed,
        extra_run_information={
            "training_dataset": "HC3",
            "evaluation_protocol": "zero_shot_cross_dataset_transfer",
            "retrained": False,
            "features_refit": False,
            "threshold_retuned": False,
        },
    )
    return {
        "model": name,
        "threshold": threshold,
        "macro_f1": float(metrics["macro_f1"]),
        "accuracy": float(metrics["accuracy"]),
        "auroc": float(metrics["auroc"]),
        "human_precision": float(metrics["human_precision"]),
        "human_recall": float(metrics["human_recall"]),
        "human_f1": float(metrics["human_f1"]),
        "ai_precision": float(metrics["ai_precision"]),
        "ai_recall": float(metrics["ai_recall"]),
        "ai_f1": float(metrics["ai_f1"]),
        "human_predicted_as_ai": int(metrics["human_predicted_as_ai"]),
        "ai_predicted_as_human": int(metrics["ai_predicted_as_human"]),
        "total_errors": int(metrics["human_predicted_as_ai"])
        + int(metrics["ai_predicted_as_human"]),
        "inference_seconds": elapsed,
    }


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")
    data = load_data()
    texts = data["text"].astype(str)
    print(f"MAGE external-test samples: {len(data):,}")
    print(data["label_name"].value_counts().to_string())
    print("Protocol: frozen HC3 models, features, vocabulary, and thresholds")
    rows = []

    print("\nEvaluating surface-only baseline")
    checkpoint = joblib.load("checkpoints/surface_baseline/model.joblib")
    model = checkpoint["model"]
    features = surface_transform(data)
    ai_column = list(model.named_steps["classifier"].classes_).index(1)
    start = time.perf_counter()
    probabilities = model.predict_proba(features)[:, ai_column]
    elapsed = time.perf_counter() - start
    rows.append(save_result("surface_only", data, probabilities,
                            float(checkpoint["threshold"]), elapsed))

    print("\nEvaluating TF-IDF logistic regression")
    checkpoint = joblib.load("checkpoints/logistic_regression/model.joblib")
    features = checkpoint["vectorizer"].transform(texts)
    classifier = checkpoint["classifier"]
    ai_column = list(classifier.classes_).index(1)
    start = time.perf_counter()
    probabilities = classifier.predict_proba(features)[:, ai_column]
    elapsed = time.perf_counter() - start
    rows.append(save_result("logistic_regression", data, probabilities,
                            float(checkpoint["threshold"]), elapsed))

    print("\nEvaluating TF-IDF MLP")
    vectorizer = joblib.load("checkpoints/tfidf_mlp/vectorizer.joblib")
    checkpoint = torch.load("checkpoints/tfidf_mlp/model.pt", map_location=device,
                            weights_only=False)
    model = TfidfMLP(int(checkpoint["input_dim"]), int(checkpoint["hidden_dim"]),
                     float(checkpoint["dropout"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    probabilities, elapsed = mlp_probabilities(model, vectorizer.transform(texts), device)
    rows.append(save_result("tfidf_mlp", data, probabilities,
                            float(checkpoint["threshold"]), elapsed))

    vocabulary = load_vocabulary()
    max_length = maximum_length()
    ids, lengths, original_lengths = encode_texts(
        texts, vocabulary, max_length=max_length, lowercase=True
    )
    token_count = int(lengths.sum())
    total_unknown = int((ids == vocabulary.unk_id).sum())
    unknown_rate = total_unknown / token_count if token_count else 0.0
    truncated = int((original_lengths > max_length).sum())
    print(f"\nSequence encoding: max_length={max_length}, truncated={truncated:,}, "
          f"UNK rate={unknown_rate:.2%}")

    print("\nEvaluating TextCNN")
    checkpoint = torch.load("checkpoints/text_cnn/model.pt", map_location=device,
                            weights_only=False)
    model = TextCNN(
        vocabulary_size=int(checkpoint["vocabulary_size"]),
        embedding_dim=int(checkpoint["embedding_dim"]),
        filter_count=int(checkpoint["filter_count"]),
        kernel_sizes=list(checkpoint["kernel_sizes"]),
        dropout=float(checkpoint["dropout"]),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    probabilities, elapsed = sequence_probabilities(model, ids, lengths, device)
    rows.append(save_result("text_cnn", data, probabilities,
                            float(checkpoint["threshold"]), elapsed))

    for name, path in (("vanilla_rnn", "checkpoints/vanilla_rnn/model.pt"),
                       ("bilstm", "checkpoints/bilstm/model.pt")):
        print(f"\nEvaluating {name}")
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = RecurrentTextClassifier(
            vocabulary_size=int(checkpoint["vocabulary_size"]),
            embedding_dim=int(checkpoint["embedding_dim"]),
            hidden_dim=int(checkpoint["hidden_dim"]),
            cell_type=str(checkpoint["cell_type"]),
            bidirectional=bool(checkpoint["bidirectional"]),
            dropout=float(checkpoint["dropout"]),
        ).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        probabilities, elapsed = sequence_probabilities(model, ids, lengths, device)
        rows.append(save_result(name, data, probabilities,
                                float(checkpoint["threshold"]), elapsed))

    summary = pd.DataFrame(rows).sort_values("macro_f1", ascending=False,
                                             ignore_index=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    summary["sequence_max_length"] = max_length
    summary["sequence_truncated_count"] = truncated
    summary["sequence_unknown_rate"] = unknown_rate
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_PATH, index=False)
    print("\nMAGE zero-shot transfer summary")
    columns = ["rank", "model", "macro_f1", "accuracy", "auroc",
               "human_recall", "ai_recall", "total_errors"]
    print(summary[columns].to_string(index=False,
                                     float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved summary: {SUMMARY_PATH}")
    print("MAGE frozen-model transfer evaluation: COMPLETE")


if __name__ == "__main__":
    main()
