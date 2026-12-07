"""Create deterministic, domain-stratified, question-grouped HC3 splits.

All answers associated with one question_id are assigned to the same split.
This prevents question-level information leakage between train, validation,
and test data.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


SPLIT_ORDER = ("train", "validation", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/hc3_deduplicated.parquet"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_ratios(args: argparse.Namespace) -> None:
    ratios = (args.train_ratio, args.validation_ratio, args.test_ratio)
    if any(ratio <= 0 for ratio in ratios):
        raise ValueError("Every split ratio must be greater than zero.")
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must total 1.0; received {sum(ratios)}")


def build_manifest(
    data: pd.DataFrame,
    train_ratio: float,
    validation_ratio: float,
    seed: int,
) -> pd.DataFrame:
    questions = (
        data[["question_id", "domain"]]
        .drop_duplicates()
        .sort_values(["domain", "question_id"])
        .reset_index(drop=True)
    )

    domain_counts = questions.groupby("question_id")["domain"].nunique()
    if not domain_counts.eq(1).all():
        raise ValueError("At least one question_id is associated with multiple domains.")

    rng = np.random.default_rng(seed)
    manifest_parts: list[pd.DataFrame] = []

    for domain, group in questions.groupby("domain", sort=True):
        question_ids = group["question_id"].to_numpy(copy=True)
        rng.shuffle(question_ids)
        count = len(question_ids)

        train_end = int(round(count * train_ratio))
        validation_count = int(round(count * validation_ratio))
        validation_end = train_end + validation_count

        # Protect against rounding pushing the first two splits past the end.
        validation_end = min(validation_end, count)

        assignments = (
            ["train"] * train_end
            + ["validation"] * (validation_end - train_end)
            + ["test"] * (count - validation_end)
        )

        manifest_parts.append(
            pd.DataFrame(
                {
                    "question_id": question_ids,
                    "domain": domain,
                    "split": assignments,
                }
            )
        )

    return (
        pd.concat(manifest_parts, ignore_index=True)
        .sort_values("question_id")
        .reset_index(drop=True)
    )


def manifest_fingerprint(manifest: pd.DataFrame) -> str:
    canonical = manifest.sort_values("question_id").to_csv(index=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def audit(data: pd.DataFrame, manifest: pd.DataFrame) -> None:
    failed = False

    question_sets = {
        split: set(manifest.loc[manifest["split"] == split, "question_id"])
        for split in SPLIT_ORDER
    }
    overlap_counts = {
        "train-validation": len(question_sets["train"] & question_sets["validation"]),
        "train-test": len(question_sets["train"] & question_sets["test"]),
        "validation-test": len(
            question_sets["validation"] & question_sets["test"]
        ),
    }

    print("\nQuestion-leakage checks")
    for pair, count in overlap_counts.items():
        passed = count == 0
        failed |= not passed
        print(f"{pair} overlap: {count:,} [{'PASS' if passed else 'FAIL'}]")

    original_questions = set(data["question_id"])
    assigned_questions = set(manifest["question_id"])
    coverage_passed = original_questions == assigned_questions
    failed |= not coverage_passed
    print(
        f"all questions assigned exactly once: "
        f"[{'PASS' if coverage_passed else 'FAIL'}]"
    )

    valid_splits = set(manifest["split"]) == set(SPLIT_ORDER)
    failed |= not valid_splits
    print(f"split names valid: [{'PASS' if valid_splits else 'FAIL'}]")

    print("\nQuestion counts by domain and split")
    question_table = pd.crosstab(manifest["domain"], manifest["split"])
    print(question_table.reindex(columns=SPLIT_ORDER).to_string())

    split_data = data.merge(
        manifest[["question_id", "split"]],
        on="question_id",
        how="left",
        validate="many_to_one",
    )

    no_missing_split = split_data["split"].notna().all()
    failed |= not no_missing_split
    print(
        f"\nall samples assigned: "
        f"[{'PASS' if no_missing_split else 'FAIL'}]"
    )

    print("\nSample counts by split and class")
    sample_table = pd.crosstab(split_data["split"], split_data["label_name"])
    print(sample_table.reindex(index=SPLIT_ORDER).to_string())

    print("\nSample counts by split and domain")
    domain_table = pd.crosstab(split_data["split"], split_data["domain"])
    print(domain_table.reindex(index=SPLIT_ORDER).to_string())

    if failed:
        raise RuntimeError("HC3 split audit failed.")


def main() -> None:
    args = parse_args()
    validate_ratios(args)

    if not args.input.exists():
        raise FileNotFoundError(
            f"Input not found: {args.input}. Run prepare_hc3.py and "
            "deduplicate_hc3.py first."
        )

    print(f"Reading flattened HC3 dataset from: {args.input}")
    data = pd.read_parquet(args.input)

    required = {"question_id", "domain", "text", "label", "label_name"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    manifest = build_manifest(
        data=data,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    audit(data, manifest)

    split_data = data.merge(
        manifest[["question_id", "split"]],
        on="question_id",
        how="left",
        validate="many_to_one",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLIT_ORDER:
        output_path = args.output_dir / f"hc3_{split}.parquet"
        subset = split_data.loc[split_data["split"] == split].copy()
        subset.to_parquet(output_path, index=False)
        print(f"Saved {split}: {output_path} ({len(subset):,} samples)")

    manifest_path = args.output_dir / "hc3_split_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    statistics = (
        split_data.groupby(["split", "domain", "label_name"], observed=True)
        .size()
        .rename("sample_count")
        .reset_index()
    )
    statistics_path = args.output_dir / "hc3_split_statistics.csv"
    statistics.to_csv(statistics_path, index=False)

    print(f"Saved manifest: {manifest_path}")
    print(f"Saved statistics: {statistics_path}")
    print(f"Manifest SHA-256: {manifest_fingerprint(manifest)}")
    print(f"Seed: {args.seed}")
    print("HC3 grouped splitting and audit: PASS")


if __name__ == "__main__":
    main()
