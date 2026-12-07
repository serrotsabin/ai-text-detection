"""Train and evaluate TextCNN on the frozen HC3 sequence data."""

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
from src.evaluation.metrics import (
    calculate_binary_metrics,
    select_threshold_by_macro_f1,
)
from src.models.text_cnn import TextCNN


SPLITS = ("train", "validation", "test")
SPLIT_FINGERPRINT = (
    "e8872cc801c6c87c42e6c643d6002740e5fb209136dc9712ab12436d77537d5e"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/text_cnn.yaml"))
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


def load_sequence_split(directory: Path, split: str) -> dict[str, np.ndarray]:
    path = directory / f"hc3_{split}_sequences.npz"
    if not path.exists():
        raise FileNotFoundError(f"Sequence data not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    required = {"input_ids", "lengths", "labels", "sample_ids"}
    missing = required.difference(data)
    if missing:
        raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
    return data


def load_metadata(path: str | Path, split: str) -> pd.DataFrame:
    path = Path(path)
    frame = pd.read_parquet(path)
    if "split" in frame.columns and not frame["split"].eq(split).all():
        raise ValueError(f"{path} contains rows outside the {split} split.")
    return frame


def verify_alignment(data: dict[str, np.ndarray], metadata: pd.DataFrame) -> None:
    if len(metadata) != len(data["labels"]):
        raise ValueError("Sequence and metadata row counts differ.")
    if not np.array_equal(
        data["sample_ids"], metadata["sample_id"].astype(str).to_numpy()
    ):
        raise ValueError("Sequence sample IDs do not align with metadata.")
    if not np.array_equal(data["labels"], metadata["label"].to_numpy()):
        raise ValueError("Sequence labels do not align with metadata.")


def make_batches(
    sample_count: int,
    batch_size: int,
    *,
    shuffle: bool,
    rng: np.random.Generator,
) -> Iterator[np.ndarray]:
    indices = np.arange(sample_count)
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, sample_count, batch_size):
        yield indices[start : start + batch_size]


def tensor_batch(
    data: dict[str, np.ndarray], indices: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_ids = torch.from_numpy(
        data["input_ids"][indices].astype(np.int64, copy=False)
    ).to(device)
    lengths = torch.from_numpy(
        data["lengths"][indices].astype(np.int64, copy=False)
    ).to(device)
    labels = torch.from_numpy(
        data["labels"][indices].astype(np.float32, copy=False)
    ).to(device)
    return input_ids, lengths, labels


def predict_probabilities(
    model: TextCNN,
    data: dict[str, np.ndarray],
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    model.eval()
    values: list[float] = []
    rng = np.random.default_rng(0)
    start_time = time.perf_counter()
    with torch.no_grad():
        for indices in make_batches(
            len(data["labels"]), batch_size, shuffle=False, rng=rng
        ):
            input_ids, lengths, _ = tensor_batch(data, indices, device)
            probabilities = torch.sigmoid(model(input_ids, lengths))
            values.extend(probabilities.detach().cpu().tolist())
    return np.asarray(values, dtype=np.float64), time.perf_counter() - start_time


def build_model(
    vocabulary_size: int,
    model_config: dict[str, Any],
    experiment: dict[str, Any],
) -> TextCNN:
    return TextCNN(
        vocabulary_size=vocabulary_size,
        embedding_dim=int(model_config["embedding_dim"]),
        filter_count=int(experiment["filter_count"]),
        kernel_sizes=model_config["kernel_sizes"],
        dropout=float(experiment["dropout"]),
        padding_idx=0,
    )


def train_experiment(
    *,
    experiment: dict[str, Any],
    vocabulary_size: int,
    model_config: dict[str, Any],
    training_config: dict[str, Any],
    train_data: dict[str, np.ndarray],
    validation_data: dict[str, np.ndarray],
    thresholds: np.ndarray,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    set_seed(seed)
    model = build_model(vocabulary_size, model_config, experiment).to(device)
    train_labels = train_data["labels"]
    validation_labels = validation_data["labels"]

    if bool(training_config["use_class_weight"]):
        human_count = int((train_labels == 0).sum())
        ai_count = int((train_labels == 1).sum())
        pos_weight = torch.tensor(
            [human_count / ai_count], dtype=torch.float32, device=device
        )
    else:
        pos_weight = None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(experiment["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )

    batch_size = int(training_config["batch_size"])
    patience = int(training_config["patience"])
    rng = np.random.default_rng(seed)
    best_score = -np.inf
    best_epoch = 0
    best_threshold = 0.5
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    for epoch in range(1, int(training_config["max_epochs"]) + 1):
        model.train()
        loss_sum = 0.0
        observed = 0
        for indices in make_batches(
            len(train_labels), batch_size, shuffle=True, rng=rng
        ):
            input_ids, lengths, labels = tensor_batch(train_data, indices, device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(input_ids, lengths), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), float(training_config["gradient_clip"])
            )
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(indices)
            observed += len(indices)

        validation_probabilities, inference_seconds = predict_probabilities(
            model, validation_data, batch_size, device
        )
        threshold, macro_f1 = select_threshold_by_macro_f1(
            validation_labels,
            validation_probabilities,
            candidate_thresholds=thresholds,
        )
        metrics = calculate_binary_metrics(
            validation_labels, validation_probabilities, threshold
        )
        row = {
            "experiment": experiment["name"],
            "epoch": epoch,
            "train_loss": loss_sum / observed,
            "validation_macro_f1": macro_f1,
            "validation_auroc": metrics["auroc"],
            "validation_human_recall": metrics["human_recall"],
            "validation_ai_recall": metrics["ai_recall"],
            "threshold": threshold,
            "validation_inference_seconds": inference_seconds,
        }
        history.append(row)
        print(
            f"  epoch {epoch:02d}: loss={row['train_loss']:.4f}, "
            f"val Macro F1={macro_f1:.4f}, AUROC={metrics['auroc']:.4f}, "
            f"threshold={threshold:.2f}"
        )

        if macro_f1 > best_score + 1e-6:
            best_score = macro_f1
            best_epoch = epoch
            best_threshold = threshold
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"  early stopping after epoch {epoch}")
                break

    training_seconds = time.perf_counter() - start_time
    if best_state is None:
        raise RuntimeError("TextCNN training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    validation_probabilities, validation_inference_seconds = predict_probabilities(
        model, validation_data, batch_size, device
    )
    validation_metrics = calculate_binary_metrics(
        validation_labels, validation_probabilities, best_threshold
    )
    return {
        "experiment": dict(experiment),
        "model": model,
        "state_dict": best_state,
        "best_epoch": best_epoch,
        "threshold": best_threshold,
        "validation_probabilities": validation_probabilities,
        "validation_metrics": validation_metrics,
        "validation_inference_seconds": validation_inference_seconds,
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

    sequence_directory = Path(config["data"]["sequence_directory"])
    sequence_data = {
        split: load_sequence_split(sequence_directory, split) for split in SPLITS
    }
    metadata = {
        split: load_metadata(config["data"][f"{split}_metadata"], split)
        for split in SPLITS
    }
    for split in SPLITS:
        verify_alignment(sequence_data[split], metadata[split])
    print(
        "Samples — "
        + ", ".join(
            f"{split}: {len(sequence_data[split]['labels']):,}" for split in SPLITS
        )
    )

    vocabulary_path = Path(config["data"]["vocabulary_path"])
    with vocabulary_path.open("r", encoding="utf-8") as file:
        vocabulary_data = json.load(file)
    if vocabulary_data.get("split_manifest_sha256") != SPLIT_FINGERPRINT:
        raise ValueError("Vocabulary split fingerprint does not match this run.")
    vocabulary_size = len(vocabulary_data["tokens"])
    thresholds_config = config["threshold"]
    thresholds = np.round(
        np.arange(
            float(thresholds_config["start"]),
            float(thresholds_config["stop"])
            + float(thresholds_config["step"]) / 2.0,
            float(thresholds_config["step"]),
        ),
        10,
    )

    all_results: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    for index, experiment in enumerate(config["experiments"]):
        print(f"\nTraining experiment: {experiment['name']}")
        result = train_experiment(
            experiment=experiment,
            vocabulary_size=vocabulary_size,
            model_config=config["model"],
            training_config=config["training"],
            train_data=sequence_data["train"],
            validation_data=sequence_data["validation"],
            thresholds=thresholds,
            seed=seed + index,
            device=device,
        )
        all_results.append(result)
        history.extend(result["history"])

    best = max(
        all_results,
        key=lambda result: (
            result["validation_metrics"]["macro_f1"],
            result["validation_metrics"]["auroc"],
            -int(result["experiment"]["filter_count"]),
        ),
    )
    model: TextCNN = best["model"]
    experiment = best["experiment"]
    threshold = float(best["threshold"])
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    print("\nSelected configuration")
    print(f"experiment: {experiment['name']}")
    print(f"filter_count: {experiment['filter_count']}")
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
        for result in all_results
    ]
    tuning_path = Path(output["tuning_path"])
    tuning_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tuning_rows).sort_values(
        ["validation_macro_f1", "validation_auroc"], ascending=False
    ).to_csv(tuning_path, index=False)

    common = {
        "experiment": experiment["name"],
        "embedding_dim": config["model"]["embedding_dim"],
        "filter_count": experiment["filter_count"],
        "kernel_sizes": config["model"]["kernel_sizes"],
        "dropout": experiment["dropout"],
        "learning_rate": experiment["learning_rate"],
        "best_epoch": best["best_epoch"],
        "vocabulary_size": vocabulary_size,
        "maximum_sequence_length": vocabulary_data["maximum_sequence_length"],
        "class_weighted_loss": bool(config["training"]["use_class_weight"]),
        "split_manifest_sha256": SPLIT_FINGERPRINT,
        "device": str(device),
    }
    evaluate_and_save(
        y_true=sequence_data["validation"]["labels"],
        ai_probabilities=best["validation_probabilities"],
        metadata=metadata["validation"],
        output_dir=output["validation_dir"],
        model_name="text_cnn",
        dataset_name="HC3",
        split_name="validation",
        threshold=threshold,
        seed=seed,
        training_seconds=best["training_seconds"],
        inference_seconds=best["validation_inference_seconds"],
        parameter_count=parameter_count,
        extra_run_information=common,
    )

    test_probabilities, test_inference_seconds = predict_probabilities(
        model,
        sequence_data["test"],
        int(config["training"]["batch_size"]),
        device,
    )
    test_result = evaluate_and_save(
        y_true=sequence_data["test"]["labels"],
        ai_probabilities=test_probabilities,
        metadata=metadata["test"],
        output_dir=output["test_dir"],
        model_name="text_cnn",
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
            "filter_count": int(experiment["filter_count"]),
            "kernel_sizes": list(config["model"]["kernel_sizes"]),
            "dropout": float(experiment["dropout"]),
            "threshold": threshold,
            "config": config,
            "split_manifest_sha256": SPLIT_FINGERPRINT,
        },
        model_path,
    )
    print(f"Saved history: {history_path}")
    print(f"Saved tuning table: {tuning_path}")
    print(f"Saved model: {model_path}")
    print(f"Final test Macro F1: {test_result['macro_f1']:.4f}")
    print(f"Final test AUROC: {test_result['auroc']:.4f}")
    print("TextCNN training: COMPLETE")


if __name__ == "__main__":
    main()
