"""Benchmark frozen HC3 detectors from raw text to AI probabilities.

The timed region includes feature extraction/tokenization and model inference.
It excludes reading data, loading checkpoints, constructing models, metrics, and plots.
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data.text_pipeline import Vocabulary, encode_texts
from src.models.recurrent_classifier import RecurrentTextClassifier
from src.models.text_cnn import TextCNN
from src.models.tfidf_mlp import TfidfMLP
from src.training.train_surface_baseline import transform as surface_transform


TEST_PATH = Path("data/processed/hc3_test.parquet")
SEQUENCE_DIR = Path("data/processed/sequences")
OUTPUT_PATH = Path("results/tables/end_to_end_efficiency.csv")
REPEATS = 5
SEED = 42


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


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
    path = SEQUENCE_DIR / "hc3_test_sequences.npz"
    with np.load(path, allow_pickle=False) as data:
        return int(data["input_ids"].shape[1])


def sequence_probabilities(
    model: torch.nn.Module,
    ids: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    model.eval()
    output: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            stop = min(start + batch_size, len(ids))
            batch_ids = torch.as_tensor(
                ids[start:stop], dtype=torch.long, device=device
            )
            batch_lengths = torch.as_tensor(
                lengths[start:stop], dtype=torch.long, device=device
            )
            probabilities = torch.sigmoid(model(batch_ids, batch_lengths))
            output.append(probabilities.detach().cpu().numpy())
    return np.concatenate(output).astype(np.float64, copy=False)


def mlp_probabilities(
    model: torch.nn.Module,
    features,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    output: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            stop = min(start + batch_size, features.shape[0])
            inputs = torch.from_numpy(
                features[start:stop].toarray().astype(np.float32, copy=False)
            ).to(device)
            probabilities = torch.sigmoid(model(inputs))
            output.append(probabilities.detach().cpu().numpy())
    return np.concatenate(output).astype(np.float64, copy=False)


def transformer_probabilities(
    model: torch.nn.Module,
    tokenizer,
    texts: pd.Series,
    *,
    maximum_length: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    encoded = tokenizer(
        texts.tolist(),
        padding=True,
        truncation=True,
        max_length=maximum_length,
        return_tensors="pt",
    )
    output: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            stop = min(start + batch_size, len(texts))
            batch = {
                key: value[start:stop].to(device)
                for key, value in encoded.items()
            }
            logits = model(**batch).logits
            output.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(output).astype(np.float64, copy=False)


def parameter_count(model) -> int:
    if isinstance(model, torch.nn.Module):
        return int(sum(parameter.numel() for parameter in model.parameters()))
    classifier = (
        model.named_steps["classifier"]
        if hasattr(model, "named_steps")
        else model
    )
    return int(classifier.coef_.size + classifier.intercept_.size)


def checkpoint_megabytes(paths: list[Path]) -> float:
    return sum(path.stat().st_size for path in paths) / (1024.0**2)


def expected_probabilities(name: str, sample_ids: np.ndarray) -> np.ndarray:
    path = Path("results") / name / "hc3_test" / "predictions.parquet"
    saved = pd.read_parquet(path)
    saved_ids = saved["sample_id"].astype(str).to_numpy()
    if not np.array_equal(saved_ids, sample_ids):
        raise RuntimeError(f"Saved prediction order differs for {name}.")
    return saved["ai_probability"].to_numpy(dtype=np.float64)


def benchmark(
    *,
    name: str,
    pipeline: Callable[[], np.ndarray],
    sample_ids: np.ndarray,
    sample_count: int,
    model,
    checkpoint_paths: list[Path],
    device: torch.device,
    verification_rtol: float = 1e-5,
    verification_atol: float = 1e-5,
) -> dict[str, object]:
    print(f"\nBenchmarking {name}")
    warmup = pipeline()
    synchronize(device)
    if warmup.shape != (sample_count,):
        raise RuntimeError(f"Unexpected output shape for {name}: {warmup.shape}")

    expected = expected_probabilities(name, sample_ids)
    maximum_difference = float(np.max(np.abs(warmup - expected)))
    if not np.allclose(
        warmup,
        expected,
        rtol=verification_rtol,
        atol=verification_atol,
    ):
        raise RuntimeError(
            f"{name} does not reproduce saved predictions; "
            f"max difference={maximum_difference:.8g}"
        )

    timings: list[float] = []
    reference = warmup
    for repeat in range(1, REPEATS + 1):
        synchronize(device)
        start = time.perf_counter()
        probabilities = pipeline()
        synchronize(device)
        elapsed = time.perf_counter() - start
        if not np.allclose(probabilities, reference, rtol=1e-6, atol=1e-6):
            raise RuntimeError(f"Nondeterministic predictions for {name}.")
        timings.append(elapsed)
        print(f"  repeat {repeat}: {elapsed:.4f} seconds")

    values = np.asarray(timings, dtype=np.float64)
    median_seconds = float(np.median(values))
    return {
        "model": name,
        "sample_count": sample_count,
        "repeats": REPEATS,
        "median_seconds": median_seconds,
        "mean_seconds": float(values.mean()),
        "std_seconds": float(values.std(ddof=1)) if REPEATS > 1 else 0.0,
        "minimum_seconds": float(values.min()),
        "maximum_seconds": float(values.max()),
        "milliseconds_per_sample": 1000.0 * median_seconds / sample_count,
        "samples_per_second": sample_count / median_seconds,
        "parameter_count": parameter_count(model),
        "checkpoint_megabytes": checkpoint_megabytes(checkpoint_paths),
        "maximum_saved_probability_difference": maximum_difference,
        "device": str(device),
        "timing_scope": "raw_text_to_ai_probability",
    }


def main() -> None:
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Missing HC3 test data: {TEST_PATH}")
    data = pd.read_parquet(TEST_PATH).copy()
    required = {"sample_id", "text", "label"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"HC3 test data is missing columns: {sorted(missing)}")
    texts = data["text"].astype(str)
    sample_ids = data["sample_id"].astype(str).to_numpy()
    sample_count = len(data)

    print(f"Device: {device}")
    print(f"Platform: {platform.platform()}")
    print(f"HC3 test samples: {sample_count:,}")
    print("Timing scope: raw text -> AI probabilities")
    print("Excluded: file/checkpoint loading, metrics, and plots")

    rows: list[dict[str, object]] = []

    surface_path = Path("checkpoints/surface_baseline/model.joblib")
    surface_checkpoint = joblib.load(surface_path)
    surface_model = surface_checkpoint["model"]
    surface_ai_column = list(
        surface_model.named_steps["classifier"].classes_
    ).index(1)

    def surface_pipeline() -> np.ndarray:
        features = surface_transform(data)
        return surface_model.predict_proba(features)[:, surface_ai_column]

    rows.append(benchmark(name="surface_baseline", pipeline=surface_pipeline,
        sample_ids=sample_ids, sample_count=sample_count, model=surface_model,
        checkpoint_paths=[surface_path], device=device))

    logistic_path = Path("checkpoints/logistic_regression/model.joblib")
    logistic_checkpoint = joblib.load(logistic_path)
    logistic_vectorizer = logistic_checkpoint["vectorizer"]
    logistic_model = logistic_checkpoint["classifier"]
    logistic_ai_column = list(logistic_model.classes_).index(1)

    def logistic_pipeline() -> np.ndarray:
        features = logistic_vectorizer.transform(texts)
        return logistic_model.predict_proba(features)[:, logistic_ai_column]

    rows.append(benchmark(name="logistic_regression", pipeline=logistic_pipeline,
        sample_ids=sample_ids, sample_count=sample_count, model=logistic_model,
        checkpoint_paths=[logistic_path], device=device))

    mlp_vectorizer_path = Path("checkpoints/tfidf_mlp/vectorizer.joblib")
    mlp_model_path = Path("checkpoints/tfidf_mlp/model.pt")
    mlp_vectorizer = joblib.load(mlp_vectorizer_path)
    mlp_checkpoint = torch.load(mlp_model_path, map_location=device, weights_only=False)
    mlp_model = TfidfMLP(int(mlp_checkpoint["input_dim"]),
        int(mlp_checkpoint["hidden_dim"]), float(mlp_checkpoint["dropout"])).to(device)
    mlp_model.load_state_dict(mlp_checkpoint["model_state_dict"])

    def mlp_pipeline() -> np.ndarray:
        return mlp_probabilities(mlp_model, mlp_vectorizer.transform(texts), device)

    rows.append(benchmark(name="tfidf_mlp", pipeline=mlp_pipeline,
        sample_ids=sample_ids, sample_count=sample_count, model=mlp_model,
        checkpoint_paths=[mlp_vectorizer_path, mlp_model_path], device=device))

    vocabulary = load_vocabulary()
    max_length = maximum_length()

    def encoded_sequence() -> tuple[np.ndarray, np.ndarray]:
        ids, lengths, _ = encode_texts(
            texts, vocabulary, max_length=max_length, lowercase=True
        )
        return ids, lengths

    cnn_path = Path("checkpoints/text_cnn/model.pt")
    cnn_checkpoint = torch.load(cnn_path, map_location=device, weights_only=False)
    cnn_model = TextCNN(vocabulary_size=int(cnn_checkpoint["vocabulary_size"]),
        embedding_dim=int(cnn_checkpoint["embedding_dim"]),
        filter_count=int(cnn_checkpoint["filter_count"]),
        kernel_sizes=list(cnn_checkpoint["kernel_sizes"]),
        dropout=float(cnn_checkpoint["dropout"])).to(device)
    cnn_model.load_state_dict(cnn_checkpoint["model_state_dict"])

    def cnn_pipeline() -> np.ndarray:
        ids, lengths = encoded_sequence()
        return sequence_probabilities(cnn_model, ids, lengths, device)

    rows.append(benchmark(name="text_cnn", pipeline=cnn_pipeline,
        sample_ids=sample_ids, sample_count=sample_count, model=cnn_model,
        checkpoint_paths=[cnn_path], device=device))

    recurrent_specs = (("vanilla_rnn", Path("checkpoints/vanilla_rnn/model.pt")),
                       ("bilstm", Path("checkpoints/bilstm/model.pt")))
    for name, checkpoint_path in recurrent_specs:
        recurrent_checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        recurrent_model = RecurrentTextClassifier(
            vocabulary_size=int(recurrent_checkpoint["vocabulary_size"]),
            embedding_dim=int(recurrent_checkpoint["embedding_dim"]),
            hidden_dim=int(recurrent_checkpoint["hidden_dim"]),
            cell_type=str(recurrent_checkpoint["cell_type"]),
            bidirectional=bool(recurrent_checkpoint["bidirectional"]),
            dropout=float(recurrent_checkpoint["dropout"]),
        ).to(device)
        recurrent_model.load_state_dict(recurrent_checkpoint["model_state_dict"])

        def recurrent_pipeline(current_model=recurrent_model) -> np.ndarray:
            ids, lengths = encoded_sequence()
            return sequence_probabilities(current_model, ids, lengths, device)

        rows.append(benchmark(name=name, pipeline=recurrent_pipeline,
            sample_ids=sample_ids, sample_count=sample_count, model=recurrent_model,
            checkpoint_paths=[checkpoint_path], device=device))

    distilbert_path = Path("checkpoints/distilbert")
    metadata_path = distilbert_path / "training_metadata.json"
    with metadata_path.open("r", encoding="utf-8") as file:
        distilbert_metadata = json.load(file)
    distilbert_maximum_length = int(
        distilbert_metadata.get("config", {}).get("maximum_length", 256)
    )
    distilbert_tokenizer = AutoTokenizer.from_pretrained(
        distilbert_path, local_files_only=True
    )
    distilbert_model = AutoModelForSequenceClassification.from_pretrained(
        distilbert_path, local_files_only=True
    ).to(device)

    def distilbert_pipeline() -> np.ndarray:
        return transformer_probabilities(
            distilbert_model, distilbert_tokenizer, texts,
            maximum_length=distilbert_maximum_length,
            batch_size=32, device=device,
        )

    distilbert_files = [path for path in distilbert_path.rglob("*") if path.is_file()]
    rows.append(benchmark(name="distilbert", pipeline=distilbert_pipeline,
        sample_ids=sample_ids, sample_count=sample_count, model=distilbert_model,
        checkpoint_paths=distilbert_files, device=device,
        verification_rtol=5e-4, verification_atol=5e-4))

    summary = pd.DataFrame(rows).sort_values(
        "median_seconds", ascending=True, ignore_index=True
    )
    summary.insert(0, "speed_rank", np.arange(1, len(summary) + 1))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_PATH, index=False)
    display_columns = ["speed_rank", "model", "median_seconds",
        "milliseconds_per_sample", "samples_per_second", "parameter_count",
        "checkpoint_megabytes"]
    print("\nEnd-to-end efficiency summary")
    print(summary[display_columns].to_string(
        index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved: {OUTPUT_PATH}")
    print("End-to-end efficiency benchmark: COMPLETE")


if __name__ == "__main__":
    main()
