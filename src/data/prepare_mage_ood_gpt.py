"""Prepare the official MAGE unseen-domain/unseen-generator test set.

MAGE label convention:
    0 = machine-generated
    1 = human-written

Project label convention:
    0 = human-written
    1 = AI-generated
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_INPUT = Path("data/raw/mage_test_ood_gpt.csv")
DEFAULT_OUTPUT = Path("data/processed/mage_ood_gpt_test.parquet")
DEFAULT_HC3 = Path("data/processed/hc3_deduplicated.parquet")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--hc3", type=Path, default=DEFAULT_HC3)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_raw(data: pd.DataFrame) -> None:
    required = {"text", "label"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"MAGE CSV is missing columns: {sorted(missing)}")
    if data["text"].isna().any() or data["text"].astype(str).str.strip().eq("").any():
        raise ValueError("MAGE contains missing or empty text.")
    if data["label"].isna().any():
        raise ValueError("MAGE contains missing labels.")
    if set(data["label"].unique()) != {0, 1}:
        raise ValueError("MAGE labels must be exactly {0, 1}.")
    if data.duplicated().any():
        raise ValueError("MAGE contains exact duplicate rows.")
    if data["text"].duplicated().any():
        raise ValueError("MAGE contains duplicate texts.")


def prepare(data: pd.DataFrame) -> pd.DataFrame:
    prepared = pd.DataFrame(
        {
            "sample_id": [f"mage_ood_gpt_{index:06d}" for index in range(len(data))],
            "text": data["text"].astype(str).str.strip(),
            # Invert MAGE labels to match this project's convention.
            "label": 1 - data["label"].astype(np.int64),
            "mage_original_label": data["label"].astype(np.int64),
            "dataset": "MAGE",
            "evaluation_set": "unseen_domain_unseen_generator_gpt4",
            "split": "external_test",
        }
    )
    prepared["label_name"] = prepared["label"].map({0: "human", 1: "ai"})
    return prepared


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(f"Missing raw MAGE CSV: {args.input}")

    print(f"Reading official MAGE OOD GPT test set: {args.input}")
    raw = pd.read_csv(args.input)
    validate_raw(raw)
    prepared = prepare(raw)

    checks = {
        "row count preserved": len(prepared) == len(raw),
        "sample IDs unique": prepared["sample_id"].is_unique,
        "texts nonempty": prepared["text"].str.strip().ne("").all(),
        "project labels exactly {0, 1}": set(prepared["label"].unique()) == {0, 1},
        "label inversion correct": np.array_equal(
            prepared["label"].to_numpy(),
            1 - prepared["mage_original_label"].to_numpy(),
        ),
    }
    for name, passed in checks.items():
        print(f"{name}: {'[PASS]' if passed else '[FAIL]'}")
    if not all(checks.values()):
        raise RuntimeError("At least one MAGE preparation check failed.")

    if args.hc3.exists():
        hc3 = pd.read_parquet(args.hc3, columns=["text"])
        overlap_count = len(set(prepared["text"]).intersection(set(hc3["text"])))
        print(f"Exact-text overlap with HC3: {overlap_count:,}")
        if overlap_count:
            raise RuntimeError(
                "MAGE has exact-text overlap with HC3; review before external evaluation."
            )
    else:
        print(f"HC3 overlap audit skipped; file not found: {args.hc3}")

    print("\nClass counts in project convention")
    print(prepared["label_name"].value_counts().to_string())

    prepared["word_count"] = prepared["text"].str.split().str.len()
    print("\nWord-count summary by class")
    print(
        prepared.groupby("label_name")["word_count"]
        .agg(["count", "mean", "median", "max"])
        .round(2)
        .to_string()
    )
    prepared = prepared.drop(columns="word_count")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_parquet(args.output, index=False)

    print(f"\nRaw SHA-256: {sha256(args.input)}")
    print(f"Saved processed MAGE test set: {args.output}")
    print("MAGE external-test preparation: PASS")


if __name__ == "__main__":
    main()
