"""Held-out-domain variant of train_distilbert.py (run once per --holdout-domain).

Fine-tune DistilBERT for HC3 AI-text detection and frozen MAGE transfer."""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from src.evaluation.evaluator import evaluate_and_save
from src.evaluation.metrics import select_threshold_by_macro_f1


HC3_PATHS = {
    "train": Path("data/processed/hc3_train.parquet"),
    "validation": Path("data/processed/hc3_validation.parquet"),
    "test": Path("data/processed/hc3_test.parquet"),
}
MAGE_PATH = Path("data/processed/mage_ood_gpt_test.parquet")
DEFAULT_CONFIG = Path("configs/distilbert.yaml")


class EncodedTextDataset(Dataset):
    def __init__(self, encodings: dict[str, list[list[int]]], labels: np.ndarray):
        self.encodings = encodings
        self.labels = labels.astype(np.int64, copy=False)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, object]:
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = int(self.labels[index])
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a tiny end-to-end training and evaluation check.",
    )
    parser.add_argument(
        "--holdout-domain",
        required=True,
        choices=["reddit_eli5", "finance", "open_qa", "medicine", "wiki_csai"],
        help="HC3 domain removed from training and validation; test = that domain's test split.",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_config(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    required = {
        "seed",
        "model_name",
        "maximum_length",
        "train_batch_size",
        "evaluation_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "weight_decay",
        "maximum_epochs",
        "warmup_fraction",
        "early_stopping_patience",
        "gradient_clip_norm",
        "class_weighted_loss",
        "num_workers",
        "log_every_optimizer_steps",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"Configuration is missing: {sorted(missing)}")
    return config


def load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    data = pd.read_parquet(path).copy()
    required = {"sample_id", "text", "label"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if not data["sample_id"].is_unique:
        raise ValueError(f"Sample IDs are not unique in {path}")
    if data["text"].isna().any() or data["text"].astype(str).str.strip().eq("").any():
        raise ValueError(f"Missing or empty text in {path}")
    if set(data["label"].unique()) != {0, 1}:
        raise ValueError(f"Labels in {path} must be exactly {{0, 1}}")
    return data


def balanced_smoke_sample(data: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    parts = []
    for label in (0, 1):
        subset = data.loc[data["label"] == label]
        parts.append(subset.sample(n=min(per_class, len(subset)), random_state=seed))
    return (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


def tokenize_frame(
    data: pd.DataFrame,
    tokenizer,
    maximum_length: int,
) -> tuple[EncodedTextDataset, int]:
    texts = data["text"].astype(str).tolist()
    full_lengths = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        return_length=True,
    )["length"]
    truncated_count = int(np.sum(np.asarray(full_lengths) > maximum_length))
    encodings = tokenizer(
        texts,
        add_special_tokens=True,
        truncation=True,
        max_length=maximum_length,
        padding=False,
    )
    labels = data["label"].to_numpy(dtype=np.int64)
    return EncodedTextDataset(dict(encodings), labels), truncated_count


def make_loader(
    dataset: Dataset,
    *,
    collator,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=False,
        generator=generator if shuffle else None,
    )


def predict(model, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    start = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            batch_labels = batch.pop("labels")
            inputs = {key: value.to(device) for key, value in batch.items()}
            logits = model(**inputs).logits
            probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            labels.append(batch_labels.numpy())
    elapsed = time.perf_counter() - start
    return np.concatenate(labels), np.concatenate(probabilities), elapsed


def class_weights(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    weights = len(labels) / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def metadata_columns(data: pd.DataFrame) -> list[str]:
    preferred = [
        "sample_id",
        "question_id",
        "domain",
        "label_name",
        "dataset",
        "evaluation_set",
        "split",
    ]
    return [column for column in preferred if column in data.columns]


def main() -> None:
    args = parse_args()
    config = read_config(args.config)
    seed = int(config["seed"])
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    run_name = f"distilbert_heldout_{args.holdout_domain}" + ("_smoke" if args.smoke else "")
    checkpoint_dir = Path("checkpoints") / run_name
    results_root = Path("results") / run_name
    tables_dir = Path("results/tables")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Run: {run_name}")
    print(f"Pretrained model: {config['model_name']}")

    frames = {split: load_frame(path) for split, path in HC3_PATHS.items()}
    mage = load_frame(MAGE_PATH)
    # Held-out-domain protocol: no text from the held-out domain is used for training,
    # epoch selection, or threshold selection; the test split is restricted to that domain.
    held_out = args.holdout_domain
    frames["train"] = frames["train"][frames["train"]["domain"] != held_out].reset_index(drop=True)
    frames["validation"] = frames["validation"][frames["validation"]["domain"] != held_out].reset_index(drop=True)
    frames["test"] = frames["test"][frames["test"]["domain"] == held_out].reset_index(drop=True)
    assert not set(frames["train"]["question_id"]) & set(frames["test"]["question_id"])
    print(f"Held-out domain: {held_out}")
    if args.smoke:
        frames["train"] = balanced_smoke_sample(frames["train"], 64, seed)
        frames["validation"] = balanced_smoke_sample(frames["validation"], 32, seed)
        frames["test"] = balanced_smoke_sample(frames["test"], 32, seed)
        mage = balanced_smoke_sample(mage, 32, seed)
        config = dict(config)
        config["maximum_length"] = min(64, int(config["maximum_length"]))
        config["maximum_epochs"] = 1
        config["log_every_optimizer_steps"] = 1

    print(
        "Samples — "
        + ", ".join(f"{name}: {len(frame):,}" for name, frame in frames.items())
        + f", MAGE: {len(mage):,}"
    )

    tokenizer = AutoTokenizer.from_pretrained(str(config["model_name"]), use_fast=True)
    maximum_length = int(config["maximum_length"])
    datasets = {}
    truncation_rows = []
    for split, frame in {**frames, "mage": mage}.items():
        print(f"Tokenizing {split}")
        dataset, truncated_count = tokenize_frame(frame, tokenizer, maximum_length)
        datasets[split] = dataset
        truncation_rows.append(
            {
                "split": split,
                "sample_count": len(frame),
                "maximum_length": maximum_length,
                "truncated_count": truncated_count,
                "truncated_fraction": truncated_count / len(frame),
            }
        )
        print(
            f"  truncated: {truncated_count:,}/{len(frame):,} "
            f"({truncated_count / len(frame):.2%})"
        )

    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    loaders = {
        "train": make_loader(
            datasets["train"],
            collator=collator,
            batch_size=int(config["train_batch_size"]),
            shuffle=True,
            num_workers=int(config["num_workers"]),
            seed=seed,
        )
    }
    for split in ("validation", "test", "mage"):
        loaders[split] = make_loader(
            datasets[split],
            collator=collator,
            batch_size=int(config["evaluation_batch_size"]),
            shuffle=False,
            num_workers=int(config["num_workers"]),
            seed=seed,
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(config["model_name"]),
        num_labels=2,
        id2label={0: "human", 1: "ai"},
        label2id={"human": 0, "ai": 1},
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Parameters: {parameter_count:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    accumulation = int(config["gradient_accumulation_steps"])
    updates_per_epoch = math.ceil(len(loaders["train"]) / accumulation)
    total_updates = updates_per_epoch * int(config["maximum_epochs"])
    warmup_updates = round(total_updates * float(config["warmup_fraction"]))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_updates,
        num_training_steps=total_updates,
    )
    loss_weights = (
        class_weights(frames["train"]["label"].to_numpy(), device)
        if bool(config["class_weighted_loss"])
        else None
    )
    criterion = torch.nn.CrossEntropyLoss(weight=loss_weights)

    best_score = -np.inf
    best_epoch = 0
    best_threshold = 0.5
    epochs_without_improvement = 0
    history = []
    training_start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, int(config["maximum_epochs"]) + 1):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        update_count = 0
        for batch_index, batch in enumerate(loaders["train"], start=1):
            labels = batch.pop("labels").to(device)
            inputs = {key: value.to(device) for key, value in batch.items()}
            logits = model(**inputs).logits
            loss = criterion(logits, labels)
            (loss / accumulation).backward()
            loss_sum += float(loss.detach().cpu()) * len(labels)
            sample_count += len(labels)

            should_update = batch_index % accumulation == 0 or batch_index == len(loaders["train"])
            if should_update:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(config["gradient_clip_norm"])
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                update_count += 1
                if update_count % int(config["log_every_optimizer_steps"]) == 0:
                    print(
                        f"  epoch {epoch:02d} update {update_count:,}/{updates_per_epoch:,} "
                        f"mean loss={loss_sum / sample_count:.4f}"
                    )

        validation_labels, validation_probabilities, validation_seconds = predict(
            model, loaders["validation"], device
        )
        threshold, macro_f1 = select_threshold_by_macro_f1(
            validation_labels, validation_probabilities
        )
        mean_loss = loss_sum / sample_count
        history.append(
            {
                "epoch": epoch,
                "training_loss": mean_loss,
                "validation_macro_f1": macro_f1,
                "threshold": threshold,
                "validation_seconds": validation_seconds,
            }
        )
        print(
            f"Epoch {epoch:02d}: loss={mean_loss:.4f}, "
            f"validation Macro F1={macro_f1:.4f}, threshold={threshold:.2f}"
        )

        if macro_f1 > best_score + 1e-8:
            best_score = macro_f1
            best_epoch = epoch
            best_threshold = float(threshold)
            epochs_without_improvement = 0
            model.save_pretrained(checkpoint_dir, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint_dir)
            with (checkpoint_dir / "training_metadata.json").open("w", encoding="utf-8") as file:
                json.dump(
                    {
                        "config": config,
                        "best_epoch": best_epoch,
                        "best_validation_macro_f1": best_score,
                        "threshold": best_threshold,
                        "parameter_count": parameter_count,
                        "device": str(device),
                    },
                    file,
                    indent=2,
                    sort_keys=True,
                )
            print(f"  saved new best checkpoint: {checkpoint_dir}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= int(config["early_stopping_patience"]):
                print("Early stopping")
                break

    training_seconds = time.perf_counter() - training_start
    pd.DataFrame(history).to_csv(
        tables_dir / f"{run_name}_training_history.csv", index=False
    )
    pd.DataFrame(truncation_rows).to_csv(
        tables_dir / f"{run_name}_tokenization_statistics.csv", index=False
    )

    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(device)
    final_rows = []
    evaluation_frames = {
        "validation": frames["validation"],
        "test": frames["test"],
        "mage": mage,
    }
    for split, frame in evaluation_frames.items():
        labels, probabilities, inference_seconds = predict(model, loaders[split], device)
        dataset_name = "HC3" if split != "mage" else "MAGE GPT-4 OOD"
        split_name = split if split != "mage" else "external_test"
        metrics = evaluate_and_save(
            y_true=labels,
            ai_probabilities=probabilities,
            metadata=frame[metadata_columns(frame)],
            output_dir=results_root / ("mage_transfer" if split == "mage" else f"hc3_{split}"),
            model_name="distilbert",
            dataset_name=dataset_name,
            split_name=split_name,
            threshold=best_threshold,
            seed=seed,
            training_seconds=training_seconds,
            inference_seconds=inference_seconds,
            parameter_count=parameter_count,
            extra_run_information={
                "pretrained_model": str(config["model_name"]),
                "maximum_length": maximum_length,
                "best_epoch": best_epoch,
                "class_weighted_loss": bool(config["class_weighted_loss"]),
                "threshold_selection_split": "HC3 validation",
                "retrained_on_mage": False,
                "threshold_retuned_on_mage": False,
                "smoke_run": args.smoke,
            },
        )
        final_rows.append(
            {
                "dataset": dataset_name,
                "split": split_name,
                "macro_f1": metrics["macro_f1"],
                "auroc": metrics["auroc"],
                "accuracy": metrics["accuracy"],
                "human_recall": metrics["human_recall"],
                "ai_recall": metrics["ai_recall"],
                "threshold": best_threshold,
                "inference_seconds": inference_seconds,
                "sample_count": len(frame),
            }
        )

    summary = pd.DataFrame(final_rows)
    summary.to_csv(tables_dir / f"{run_name}_summary.csv", index=False)
    print("\nDistilBERT summary")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Training seconds: {training_seconds:.1f}")
    print(f"Best epoch: {best_epoch}; threshold: {best_threshold:.2f}")
    print(f"DistilBERT {'smoke test' if args.smoke else 'training'}: COMPLETE")


if __name__ == "__main__":
    main()
