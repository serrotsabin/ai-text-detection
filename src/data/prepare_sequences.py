"""Prepare shared token-sequence arrays for TextCNN, RNN, and BiLSTM."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.data.text_pipeline import build_vocabulary, encode_texts, tokenize


SPLITS = ("train", "validation", "test")
SPLIT_FINGERPRINT = (
    "e8872cc801c6c87c42e6c643d6002740e5fb209136dc9712ab12436d77537d5e"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/token_sequences.yaml")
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
    required = {"sample_id", "text", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if "split" in frame.columns and not frame["split"].eq(expected_split).all():
        raise ValueError(f"{path} contains rows outside the {expected_split} split.")
    if not frame["sample_id"].is_unique:
        raise ValueError(f"{path} contains duplicate sample IDs.")
    return frame


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    token_config = config["tokenization"]
    lowercase = bool(token_config["lowercase"])

    print("Loading frozen HC3 splits")
    frames = {
        split: load_split(config["data"][f"{split}_path"], split)
        for split in SPLITS
    }
    print(
        "Samples — "
        + ", ".join(f"{split}: {len(frames[split]):,}" for split in SPLITS)
    )

    print("Building vocabulary from training text only")
    vocabulary, token_counts = build_vocabulary(
        frames["train"]["text"],
        max_size=int(token_config["vocabulary_size"]),
        min_frequency=int(token_config["minimum_frequency"]),
        lowercase=lowercase,
    )

    train_lengths = np.asarray(
        [
            len(tokenize(text, lowercase=lowercase))
            for text in frames["train"]["text"]
        ],
        dtype=np.int32,
    )
    percentile = float(token_config["length_percentile"])
    selected_length = int(math.ceil(np.percentile(train_lengths, percentile)))
    selected_length = max(
        selected_length, int(token_config["minimum_sequence_length"])
    )
    selected_length = min(
        selected_length, int(token_config["maximum_sequence_length"])
    )

    print(f"Training token types before filtering: {len(token_counts):,}")
    print(f"Final vocabulary size: {len(vocabulary):,}")
    print(f"Training length percentile: P{percentile:g}")
    print(f"Selected maximum sequence length: {selected_length:,}")

    output_directory = Path(config["output"]["directory"])
    output_directory.mkdir(parents=True, exist_ok=True)
    statistics_rows: list[dict[str, Any]] = []

    for split in SPLITS:
        frame = frames[split]
        print(f"Encoding {split}")
        input_ids, retained_lengths, original_lengths = encode_texts(
            frame["text"],
            vocabulary,
            max_length=selected_length,
            lowercase=lowercase,
        )
        labels = frame["label"].to_numpy(dtype=np.int64)
        sample_ids = frame["sample_id"].astype(str).to_numpy(dtype=str)

        if input_ids.shape != (len(frame), selected_length):
            raise RuntimeError(f"Unexpected encoded shape for {split}: {input_ids.shape}")
        if not np.array_equal(labels, frame["label"].to_numpy()):
            raise RuntimeError(f"Label alignment failed for {split}.")
        if (retained_lengths > selected_length).any():
            raise RuntimeError(f"Retained length exceeds maximum for {split}.")

        truncated = original_lengths > selected_length
        unknown_count = int((input_ids == vocabulary.unk_id).sum())
        nonpadding_count = int((input_ids != vocabulary.pad_id).sum())
        unknown_rate = unknown_count / nonpadding_count if nonpadding_count else 0.0

        output_path = output_directory / f"hc3_{split}_sequences.npz"
        np.savez_compressed(
            output_path,
            input_ids=input_ids,
            lengths=retained_lengths,
            labels=labels,
            sample_ids=sample_ids,
        )

        statistics_rows.append(
            {
                "split": split,
                "sample_count": len(frame),
                "max_sequence_length": selected_length,
                "mean_original_tokens": float(original_lengths.mean()),
                "median_original_tokens": float(np.median(original_lengths)),
                "p95_original_tokens": float(np.percentile(original_lengths, 95)),
                "maximum_original_tokens": int(original_lengths.max()),
                "truncated_samples": int(truncated.sum()),
                "truncated_percentage": float(truncated.mean() * 100.0),
                "unknown_tokens": unknown_count,
                "unknown_token_rate": unknown_rate,
            }
        )
        print(
            f"  saved {output_path}; truncated={truncated.sum():,} "
            f"({truncated.mean() * 100.0:.2f}%), UNK rate={unknown_rate:.4%}"
        )

    vocabulary_path = output_directory / config["output"]["vocabulary_file"]
    vocabulary_payload = {
        "tokens": list(vocabulary.tokens),
        "pad_id": vocabulary.pad_id,
        "unk_id": vocabulary.unk_id,
        "lowercase": lowercase,
        "maximum_sequence_length": selected_length,
        "length_percentile": percentile,
        "minimum_frequency": int(token_config["minimum_frequency"]),
        "split_manifest_sha256": SPLIT_FINGERPRINT,
    }
    with vocabulary_path.open("w", encoding="utf-8") as file:
        json.dump(vocabulary_payload, file, ensure_ascii=False, indent=2)
        file.write("\n")

    statistics = pd.DataFrame(statistics_rows)
    statistics_path = Path(config["output"]["statistics_path"])
    statistics_path.parent.mkdir(parents=True, exist_ok=True)
    statistics.to_csv(statistics_path, index=False)

    print("\nSequence statistics")
    print(
        statistics[
            [
                "split",
                "sample_count",
                "mean_original_tokens",
                "p95_original_tokens",
                "truncated_percentage",
                "unknown_token_rate",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved vocabulary: {vocabulary_path}")
    print(f"Saved statistics: {statistics_path}")
    print("Token-sequence preparation: PASS")


if __name__ == "__main__":
    main()
