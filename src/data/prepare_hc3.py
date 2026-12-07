"""Flatten the raw HC3 corpus into one labeled text sample per row.

Labels:
    0 = human-written answer
    1 = ChatGPT-generated answer

The question_id column is retained so later train/validation/test splitting can
keep every answer to the same question in exactly one split.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


EXPECTED_HUMAN = 58_546
EXPECTED_CHATGPT_RAW = 26_903
EXPECTED_EMPTY_CHATGPT = 18
EXPECTED_CHATGPT_VALID = EXPECTED_CHATGPT_RAW - EXPECTED_EMPTY_CHATGPT
EXPECTED_TOTAL_VALID = EXPECTED_HUMAN + EXPECTED_CHATGPT_VALID


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/hc3_all.parquet"),
        help="Raw HC3 parquet produced by download_hc3.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/hc3_flat.parquet"),
        help="Destination for the flattened dataset.",
    )
    return parser.parse_args()


def answer_list(value: Any) -> Iterable[Any]:
    """Return an iterable for an HC3 answer-list value."""
    if isinstance(value, (list, tuple)):
        return value
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else []
    return []


def clean_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def flatten_hc3(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    required = {"question", "human_answers", "chatgpt_answers", "source"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    records: list[dict[str, Any]] = []
    skipped = {"human": 0, "ai": 0}

    for source_row, row in raw.reset_index(drop=True).iterrows():
        question_id = f"hc3_q_{source_row:06d}"
        question = clean_text(row["question"])
        domain = clean_text(row["source"])
        raw_index = row["index"] if "index" in raw.columns else source_row

        groups = (
            ("human_answers", 0, "human"),
            ("chatgpt_answers", 1, "ai"),
        )

        for column, label, label_name in groups:
            for answer_index, answer in enumerate(answer_list(row[column])):
                text = clean_text(answer)
                if not text:
                    skipped[label_name] += 1
                    continue

                records.append(
                    {
                        "sample_id": (
                            f"{question_id}_{label_name}_{answer_index:02d}"
                        ),
                        "question_id": question_id,
                        "source_row": source_row,
                        "raw_index": raw_index,
                        "domain": domain,
                        "question": question,
                        "answer_index": answer_index,
                        "text": text,
                        "label": label,
                        "label_name": label_name,
                    }
                )

    flat = pd.DataFrame.from_records(records)
    return flat, skipped


def audit(flat: pd.DataFrame, skipped: dict[str, int]) -> None:
    human_count = int((flat["label"] == 0).sum())
    ai_count = int((flat["label"] == 1).sum())

    checks = {
        "valid human samples": (human_count, EXPECTED_HUMAN),
        "valid AI samples": (ai_count, EXPECTED_CHATGPT_VALID),
        "total valid samples": (len(flat), EXPECTED_TOTAL_VALID),
        "skipped empty AI samples": (
            skipped["ai"],
            EXPECTED_EMPTY_CHATGPT,
        ),
        "skipped empty human samples": (skipped["human"], 0),
    }

    print("\nExpected-count checks")
    failed = False
    for name, (actual, expected) in checks.items():
        passed = actual == expected
        failed |= not passed
        print(f"{name}: {actual:,} (expected {expected:,}) "
              f"[{'PASS' if passed else 'FAIL'}]")

    structural_checks = {
        "sample IDs are unique": flat["sample_id"].is_unique,
        "texts are nonempty": flat["text"].str.strip().ne("").all(),
        "question IDs are nonempty": flat["question_id"].ne("").all(),
        "labels are exactly {0, 1}": set(flat["label"].unique()) == {0, 1},
    }

    print("\nStructural checks")
    for name, passed_value in structural_checks.items():
        passed = bool(passed_value)
        failed |= not passed
        print(f"{name}: [{'PASS' if passed else 'FAIL'}]")

    print("\nClass distribution")
    print(flat["label_name"].value_counts().to_string())

    print("\nSamples by domain and class")
    domain_counts = pd.crosstab(flat["domain"], flat["label_name"])
    print(domain_counts.to_string())

    print("\nUnique questions by domain")
    print(flat.groupby("domain")["question_id"].nunique().to_string())

    if failed:
        raise RuntimeError("HC3 preprocessing audit failed.")


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(
            f"Input not found: {args.input}. Run download_hc3.py first."
        )

    print(f"Reading raw HC3 dataset from: {args.input}")
    raw = pd.read_parquet(args.input)
    print(f"Raw questions: {len(raw):,}")

    flat, skipped = flatten_hc3(raw)
    audit(flat, skipped)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    flat.to_parquet(args.output, index=False)

    print(f"\nSaved flattened HC3 dataset to: {args.output}")
    print("HC3 flattening and audit: PASS")


if __name__ == "__main__":
    main()
