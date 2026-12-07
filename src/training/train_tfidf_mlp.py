"""Train and evaluate a PyTorch MLP on TF-IDF features."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn

from src.evaluation.evaluator import evaluate_and_save
from src.evaluation.metrics import (
    calculate_binary_metrics,
    select_threshold_by_macro_f1,
)
from src.models.tfidf_mlp import TfidfMLP


SPLIT_FINGERPRINT = (
    "e8872cc801c6c87c42e6c643d6002740e5fb209136dc9712ab12436d77537d5e"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/tfidf_mlp.yaml")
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
    return frame


def threshold_grid(config: dict[str, Any]) -> np.ndarray:
    settings = config["threshold"]
    start = float(settings["start"])
    stop = float(settings["stop"])
    step = float(settings["step"])
    return np.round(np.arange(start, stop + step / 2.0, step), 10)


def batch_indices(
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


def dense_batch(
    features: sparse.spmatrix,
    indices: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    array = features[indices].toarray().astype(np.float32, copy=False)
    return torch.from_numpy(array).to(device)


def predict_probabilities(
    model: nn.Module,
    features: sparse.spmatrix,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    model.eval()
    probabilities: list[float] = []
    rng = np.random.default_rng(0)
    start_time = time.perf_counter()

    with torch.no_grad():
        for indices in batch_indices(
            features.shape[0], batch_size, shuffle=False, rng=rng
        ):
            inputs = dense_batch(features, indices, device)
            batch_probabilities = torch.sigmoid(model(inputs))
            probabilities.extend(batch_probabilities.detach().cpu().tolist())

    elapsed = time.perf_counter() - start_time
    return np.asarray(probabilities, dtype=np.float64), elapsed


def train_one_configuration(
    *,
    experiment: dict[str, Any],
    train_features: sparse.spmatrix,
    train_labels: np.ndarray,
    validation_features: sparse.spmatrix,
    validation_labels: np.ndarray,
    training_config: dict[str, Any],
    thresholds: np.ndarray,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    set_seed(seed)
    model = TfidfMLP(
        input_dim=train_features.shape[1],
        hidden_dim=int(experiment["hidden_dim"]),
        dropout=float(experiment["dropout"]),
    ).to(device)

    use_class_weight = bool(training_config["use_class_weight"])
    if use_class_weight:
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
    max_epochs = int(training_config["max_epochs"])
    patience = int(training_config["patience"])
    rng = np.random.default_rng(seed)

    best_score = -np.inf
    best_epoch = 0
    best_threshold = 0.5
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    training_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        observed = 0

        for indices in batch_indices(
            len(train_labels), batch_size, shuffle=True, rng=rng
        ):
            inputs = dense_batch(train_features, indices, device)
            targets = torch.from_numpy(
                train_labels[indices].astype(np.float32, copy=False)
            ).to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.detach().cpu()) * len(indices)
            observed += len(indices)

        validation_probabilities, validation_inference_seconds = (
            predict_probabilities(
                model, validation_features, batch_size, device
            )
        )
        selected_threshold, validation_macro_f1 = select_threshold_by_macro_f1(
            validation_labels,
            validation_probabilities,
            candidate_thresholds=thresholds,
        )
        validation_metrics = calculate_binary_metrics(
            validation_labels,
            validation_probabilities,
            selected_threshold,
        )

        epoch_row = {
            "experiment": experiment["name"],
            "epoch": epoch,
            "train_loss": total_loss / observed,
            "validation_macro_f1": validation_macro_f1,
            "validation_auroc": validation_metrics["auroc"],
            "validation_human_recall": validation_metrics["human_recall"],
            "validation_ai_recall": validation_metrics["ai_recall"],
            "threshold": selected_threshold,
            "validation_inference_seconds": validation_inference_seconds,
        }
        history.append(epoch_row)
        print(
            f"  epoch {epoch:02d}: loss={epoch_row['train_loss']:.4f}, "
            f"val Macro F1={validation_macro_f1:.4f}, "
            f"AUROC={validation_metrics['auroc']:.4f}, "
            f"threshold={selected_threshold:.2f}"
        )

        if validation_macro_f1 > best_score + 1e-6:
            best_score = validation_macro_f1
            best_epoch = epoch
            best_threshold = selected_threshold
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

    training_seconds = time.perf_counter() - training_start
    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)
    model.to(device)
    validation_probabilities, validation_inference_seconds = predict_probabilities(
        model, validation_features, batch_size, device
    )
    validation_metrics = calculate_binary_metrics(
        validation_labels, validation_probabilities, best_threshold
    )

    return {
        "experiment": copy.deepcopy(experiment),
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
    train_features = vectorizer.fit_transform(train["text"]).tocsr()
    vectorizer_seconds = time.perf_counter() - vectorizer_start
    validation_features = vectorizer.transform(validation["text"]).tocsr()
    test_features = vectorizer.transform(test["text"]).tocsr()
    feature_count = train_features.shape[1]
    print(f"TF-IDF features: {feature_count:,}")
    print(f"TF-IDF fit time: {vectorizer_seconds:.2f} seconds")

    train_labels = train["label"].to_numpy(dtype=np.int64)
    validation_labels = validation["label"].to_numpy(dtype=np.int64)
    test_labels = test["label"].to_numpy(dtype=np.int64)
    thresholds = threshold_grid(config)
    all_results: list[dict[str, Any]] = []
    all_history: list[dict[str, Any]] = []

    for index, experiment in enumerate(config["experiments"]):
        print(f"\nTraining experiment: {experiment['name']}")
        result = train_one_configuration(
            experiment=experiment,
            train_features=train_features,
            train_labels=train_labels,
            validation_features=validation_features,
            validation_labels=validation_labels,
            training_config=config["training"],
            thresholds=thresholds,
            seed=seed + index,
            device=device,
        )
        all_results.append(result)
        all_history.extend(result["history"])

    best = max(
        all_results,
        key=lambda item: (
            item["validation_metrics"]["macro_f1"],
            item["validation_metrics"]["auroc"],
            -item["model"].network[0].out_features,
        ),
    )
    selected_model: TfidfMLP = best["model"]
    selected_experiment = best["experiment"]
    selected_threshold = float(best["threshold"])
    parameter_count = sum(
        parameter.numel() for parameter in selected_model.parameters()
    )
    total_training_seconds = vectorizer_seconds + float(best["training_seconds"])

    print("\nSelected configuration")
    print(f"experiment: {selected_experiment['name']}")
    print(f"hidden_dim: {selected_experiment['hidden_dim']}")
    print(f"dropout: {selected_experiment['dropout']}")
    print(f"learning_rate: {selected_experiment['learning_rate']}")
    print(f"best_epoch: {best['best_epoch']}")
    print(f"threshold: {selected_threshold:.2f}")

    output = config["output"]
    history_path = Path(output["history_path"])
    history_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_history).to_csv(history_path, index=False)

    tuning_rows = []
    for result in all_results:
        experiment = result["experiment"]
        metrics = result["validation_metrics"]
        tuning_rows.append(
            {
                **experiment,
                "best_epoch": result["best_epoch"],
                "threshold": result["threshold"],
                "validation_macro_f1": metrics["macro_f1"],
                "validation_auroc": metrics["auroc"],
                "validation_human_recall": metrics["human_recall"],
                "validation_ai_recall": metrics["ai_recall"],
                "training_seconds": result["training_seconds"],
            }
        )
    tuning_path = Path(output["tuning_path"])
    tuning_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tuning_rows).sort_values(
        ["validation_macro_f1", "validation_auroc"], ascending=False
    ).to_csv(tuning_path, index=False)

    common_information = {
        "experiment": selected_experiment["name"],
        "hidden_dim": selected_experiment["hidden_dim"],
        "dropout": selected_experiment["dropout"],
        "learning_rate": selected_experiment["learning_rate"],
        "best_epoch": best["best_epoch"],
        "tfidf_feature_count": feature_count,
        "ngram_range": list(tfidf_config["ngram_range"]),
        "class_weighted_loss": bool(config["training"]["use_class_weight"]),
        "split_manifest_sha256": SPLIT_FINGERPRINT,
        "device": str(device),
    }

    evaluate_and_save(
        y_true=validation_labels,
        ai_probabilities=best["validation_probabilities"],
        metadata=validation,
        output_dir=output["validation_dir"],
        model_name="tfidf_mlp",
        dataset_name="HC3",
        split_name="validation",
        threshold=selected_threshold,
        seed=seed,
        training_seconds=total_training_seconds,
        inference_seconds=best["validation_inference_seconds"],
        parameter_count=parameter_count,
        extra_run_information=common_information,
    )

    batch_size = int(config["training"]["batch_size"])
    test_probabilities, test_inference_seconds = predict_probabilities(
        selected_model, test_features, batch_size, device
    )
    test_result = evaluate_and_save(
        y_true=test_labels,
        ai_probabilities=test_probabilities,
        metadata=test,
        output_dir=output["test_dir"],
        model_name="tfidf_mlp",
        dataset_name="HC3",
        split_name="test",
        threshold=selected_threshold,
        seed=seed,
        training_seconds=total_training_seconds,
        inference_seconds=test_inference_seconds,
        parameter_count=parameter_count,
        extra_run_information=common_information,
    )

    model_path = Path(output["model_path"])
    vectorizer_path = Path(output["vectorizer_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    vectorizer_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best["state_dict"],
            "input_dim": feature_count,
            "hidden_dim": int(selected_experiment["hidden_dim"]),
            "dropout": float(selected_experiment["dropout"]),
            "threshold": selected_threshold,
            "config": config,
            "split_manifest_sha256": SPLIT_FINGERPRINT,
        },
        model_path,
    )
    joblib.dump(vectorizer, vectorizer_path)

    print(f"Saved training history: {history_path}")
    print(f"Saved tuning table: {tuning_path}")
    print(f"Saved model: {model_path}")
    print(f"Saved vectorizer: {vectorizer_path}")
    print(f"Final test Macro F1: {test_result['macro_f1']:.4f}")
    print(f"Final test AUROC: {test_result['auroc']:.4f}")
    print("TF-IDF + MLP training: COMPLETE")


if __name__ == "__main__":
    main()
