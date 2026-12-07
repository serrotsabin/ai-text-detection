"""Train vanilla RNN or BiLSTM text classifiers from a YAML configuration."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from src.evaluation.evaluator import evaluate_and_save
from src.evaluation.metrics import calculate_binary_metrics, select_threshold_by_macro_f1
from src.models.recurrent_classifier import RecurrentTextClassifier


SPLITS = ("train", "validation", "test")
SPLIT_FINGERPRINT = "e8872cc801c6c87c42e6c643d6002740e5fb209136dc9712ab12436d77537d5e"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/vanilla_rnn.yaml"))
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML mapping.")
    return config


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_sequences(directory: Path, split: str) -> dict[str, np.ndarray]:
    path = directory / f"hc3_{split}_sequences.npz"
    if not path.exists():
        raise FileNotFoundError(f"Sequence data not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in archive.files}
    required = {"input_ids", "lengths", "labels", "sample_ids"}
    missing = required.difference(result)
    if missing:
        raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
    return result


def load_metadata(path: str | Path, split: str) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if "split" in frame.columns and not frame["split"].eq(split).all():
        raise ValueError(f"Metadata contains rows outside the {split} split.")
    return frame


def verify_alignment(data: dict[str, np.ndarray], metadata: pd.DataFrame) -> None:
    if len(data["labels"]) != len(metadata):
        raise ValueError("Sequence and metadata row counts differ.")
    if not np.array_equal(data["sample_ids"], metadata["sample_id"].astype(str)):
        raise ValueError("Sequence sample IDs do not align with metadata.")
    if not np.array_equal(data["labels"], metadata["label"].to_numpy()):
        raise ValueError("Sequence labels do not align with metadata.")


def batches(count: int, size: int, shuffle: bool, rng: np.random.Generator) -> Iterator[np.ndarray]:
    indices = np.arange(count)
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, count, size):
        yield indices[start : start + size]


def tensor_batch(
    data: dict[str, np.ndarray], indices: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = torch.from_numpy(data["input_ids"][indices].astype(np.int64, copy=False)).to(device)
    lengths = torch.from_numpy(data["lengths"][indices].astype(np.int64, copy=False)).to(device)
    labels = torch.from_numpy(data["labels"][indices].astype(np.float32, copy=False)).to(device)
    return ids, lengths, labels


def predict(
    model: RecurrentTextClassifier,
    data: dict[str, np.ndarray],
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    model.eval()
    values: list[float] = []
    start = time.perf_counter()
    with torch.no_grad():
        for indices in batches(len(data["labels"]), batch_size, False, np.random.default_rng(0)):
            ids, lengths, _ = tensor_batch(data, indices, device)
            values.extend(torch.sigmoid(model(ids, lengths)).detach().cpu().tolist())
    return np.asarray(values, dtype=np.float64), time.perf_counter() - start


def build_model(vocabulary_size: int, model_cfg: dict[str, Any], experiment: dict[str, Any]) -> RecurrentTextClassifier:
    return RecurrentTextClassifier(
        vocabulary_size=vocabulary_size,
        embedding_dim=int(model_cfg["embedding_dim"]),
        hidden_dim=int(experiment["hidden_dim"]),
        cell_type=str(model_cfg["cell_type"]),
        bidirectional=bool(model_cfg["bidirectional"]),
        dropout=float(experiment["dropout"]),
    )


def train_one(
    *,
    experiment: dict[str, Any],
    vocabulary_size: int,
    model_cfg: dict[str, Any],
    training_cfg: dict[str, Any],
    train_data: dict[str, np.ndarray],
    validation_data: dict[str, np.ndarray],
    threshold_values: np.ndarray,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    set_seed(seed)
    model = build_model(vocabulary_size, model_cfg, experiment).to(device)
    train_labels = train_data["labels"]
    validation_labels = validation_data["labels"]
    if bool(training_cfg["use_class_weight"]):
        pos_weight = torch.tensor(
            [(train_labels == 0).sum() / (train_labels == 1).sum()],
            dtype=torch.float32,
            device=device,
        )
    else:
        pos_weight = None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(experiment["learning_rate"]),
        weight_decay=float(training_cfg["weight_decay"]),
    )
    batch_size = int(training_cfg["batch_size"])
    rng = np.random.default_rng(seed)
    best_score = -np.inf
    best_epoch = 0
    best_threshold = 0.5
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, Any]] = []
    start = time.perf_counter()

    for epoch in range(1, int(training_cfg["max_epochs"]) + 1):
        model.train()
        loss_sum = 0.0
        seen = 0
        for indices in batches(len(train_labels), batch_size, True, rng):
            ids, lengths, labels = tensor_batch(train_data, indices, device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(ids, lengths), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(training_cfg["gradient_clip"]))
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(indices)
            seen += len(indices)

        probabilities, inference_seconds = predict(model, validation_data, batch_size, device)
        threshold, macro_f1 = select_threshold_by_macro_f1(
            validation_labels, probabilities, candidate_thresholds=threshold_values
        )
        metrics = calculate_binary_metrics(validation_labels, probabilities, threshold)
        row = {
            "experiment": experiment["name"],
            "epoch": epoch,
            "train_loss": loss_sum / seen,
            "validation_macro_f1": macro_f1,
            "validation_auroc": metrics["auroc"],
            "validation_human_recall": metrics["human_recall"],
            "validation_ai_recall": metrics["ai_recall"],
            "threshold": threshold,
            "validation_inference_seconds": inference_seconds,
        }
        history.append(row)
        print(
            f"  epoch {epoch:02d}: loss={row['train_loss']:.4f}, val Macro F1={macro_f1:.4f}, "
            f"AUROC={metrics['auroc']:.4f}, threshold={threshold:.2f}"
        )
        if macro_f1 > best_score + 1e-6:
            best_score = macro_f1
            best_epoch = epoch
            best_threshold = threshold
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= int(training_cfg["patience"]):
                print(f"  early stopping after epoch {epoch}")
                break

    training_seconds = time.perf_counter() - start
    if best_state is None:
        raise RuntimeError("Recurrent training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    probabilities, inference_seconds = predict(model, validation_data, batch_size, device)
    metrics = calculate_binary_metrics(validation_labels, probabilities, best_threshold)
    return {
        "experiment": dict(experiment),
        "model": model,
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "threshold": best_threshold,
        "validation_probabilities": probabilities,
        "validation_metrics": metrics,
        "validation_inference_seconds": inference_seconds,
        "training_seconds": training_seconds,
        "history": history,
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config["seed"])
    set_seed(seed)
    device = select_device()
    print(f"Device: {device}")

    directory = Path(config["data"]["sequence_directory"])
    data = {split: load_sequences(directory, split) for split in SPLITS}
    metadata = {
        split: load_metadata(config["data"][f"{split}_metadata"], split) for split in SPLITS
    }
    for split in SPLITS:
        verify_alignment(data[split], metadata[split])
    print("Samples — " + ", ".join(f"{s}: {len(data[s]['labels']):,}" for s in SPLITS))

    with Path(config["data"]["vocabulary_path"]).open("r", encoding="utf-8") as file:
        vocabulary = json.load(file)
    if vocabulary["split_manifest_sha256"] != SPLIT_FINGERPRINT:
        raise ValueError("Vocabulary split fingerprint does not match.")
    vocabulary_size = len(vocabulary["tokens"])
    threshold_cfg = config["threshold"]
    threshold_values = np.round(
        np.arange(
            float(threshold_cfg["start"]),
            float(threshold_cfg["stop"]) + float(threshold_cfg["step"]) / 2,
            float(threshold_cfg["step"]),
        ), 10
    )

    results: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    for index, experiment in enumerate(config["experiments"]):
        print(f"\nTraining experiment: {experiment['name']}")
        result = train_one(
            experiment=experiment,
            vocabulary_size=vocabulary_size,
            model_cfg=config["model"],
            training_cfg=config["training"],
            train_data=data["train"],
            validation_data=data["validation"],
            threshold_values=threshold_values,
            seed=seed + index,
            device=device,
        )
        results.append(result)
        history.extend(result["history"])

    best = max(
        results,
        key=lambda item: (
            item["validation_metrics"]["macro_f1"],
            item["validation_metrics"]["auroc"],
            -int(item["experiment"]["hidden_dim"]),
        ),
    )
    model: RecurrentTextClassifier = best["model"]
    experiment = best["experiment"]
    threshold = float(best["threshold"])
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model_name = "bilstm" if config["model"]["bidirectional"] else "vanilla_rnn"

    print("\nSelected configuration")
    print(f"experiment: {experiment['name']}")
    print(f"hidden_dim: {experiment['hidden_dim']}")
    print(f"best_epoch: {best['best_epoch']}")
    print(f"threshold: {threshold:.2f}")

    output = config["output"]
    history_path = Path(output["history_path"])
    history_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(history_path, index=False)
    tuning_rows = [
        {
            **result["experiment"],
            "best_epoch": result["best_epoch"],
            "threshold": result["threshold"],
            "validation_macro_f1": result["validation_metrics"]["macro_f1"],
            "validation_auroc": result["validation_metrics"]["auroc"],
            "validation_human_recall": result["validation_metrics"]["human_recall"],
            "validation_ai_recall": result["validation_metrics"]["ai_recall"],
            "training_seconds": result["training_seconds"],
        }
        for result in results
    ]
    tuning_path = Path(output["tuning_path"])
    tuning_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tuning_rows).sort_values(
        ["validation_macro_f1", "validation_auroc"], ascending=False
    ).to_csv(tuning_path, index=False)

    common = {
        "experiment": experiment["name"],
        "cell_type": config["model"]["cell_type"],
        "bidirectional": bool(config["model"]["bidirectional"]),
        "embedding_dim": config["model"]["embedding_dim"],
        "hidden_dim": experiment["hidden_dim"],
        "dropout": experiment["dropout"],
        "learning_rate": experiment["learning_rate"],
        "best_epoch": best["best_epoch"],
        "vocabulary_size": vocabulary_size,
        "maximum_sequence_length": vocabulary["maximum_sequence_length"],
        "class_weighted_loss": bool(config["training"]["use_class_weight"]),
        "split_manifest_sha256": SPLIT_FINGERPRINT,
        "device": str(device),
    }
    evaluate_and_save(
        y_true=data["validation"]["labels"],
        ai_probabilities=best["validation_probabilities"],
        metadata=metadata["validation"],
        output_dir=output["validation_dir"],
        model_name=model_name,
        dataset_name="HC3",
        split_name="validation",
        threshold=threshold,
        seed=seed,
        training_seconds=best["training_seconds"],
        inference_seconds=best["validation_inference_seconds"],
        parameter_count=parameter_count,
        extra_run_information=common,
    )
    test_probabilities, test_inference_seconds = predict(
        model, data["test"], int(config["training"]["batch_size"]), device
    )
    test_result = evaluate_and_save(
        y_true=data["test"]["labels"],
        ai_probabilities=test_probabilities,
        metadata=metadata["test"],
        output_dir=output["test_dir"],
        model_name=model_name,
        dataset_name="HC3",
        split_name="test",
        threshold=threshold,
        seed=seed,
        training_seconds=best["training_seconds"],
        inference_seconds=test_inference_seconds,
        parameter_count=parameter_count,
        extra_run_information=common,
    )
    model_path = Path(output["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best["state_dict"],
            "vocabulary_size": vocabulary_size,
            "embedding_dim": int(config["model"]["embedding_dim"]),
            "hidden_dim": int(experiment["hidden_dim"]),
            "cell_type": config["model"]["cell_type"],
            "bidirectional": bool(config["model"]["bidirectional"]),
            "dropout": float(experiment["dropout"]),
            "threshold": threshold,
            "config": config,
            "split_manifest_sha256": SPLIT_FINGERPRINT,
        }, model_path
    )
    print(f"Saved history: {history_path}")
    print(f"Saved tuning table: {tuning_path}")
    print(f"Saved model: {model_path}")
    print(f"Final test Macro F1: {test_result['macro_f1']:.4f}")
    print(f"Final test AUROC: {test_result['auroc']:.4f}")
    print(f"{model_name} training: COMPLETE")


if __name__ == "__main__":
    main()
