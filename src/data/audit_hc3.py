"""Audit prepared HC3 splits for duplicates, leakage, and text lengths.

This script is diagnostic only. It does not modify or remove dataset rows.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd


SPLITS = ("train", "validation", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/tables/data_audit"),
    )
    return parser.parse_args()


def load_splits(data_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for split in SPLITS:
        path = data_dir / f"hc3_{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Missing split file: {path}")

        frame = pd.read_parquet(path)
        frame = frame.copy()
        if "split" in frame.columns:
            incorrect = frame["split"].ne(split).sum()
            if incorrect:
                raise ValueError(
                    f"{path} contains {incorrect:,} rows assigned to another split."
                )
        else:
            frame["split"] = split
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)
    required = {
        "sample_id",
        "question_id",
        "domain",
        "text",
        "label",
        "label_name",
        "split",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return data


def structural_audit(data: pd.DataFrame) -> None:
    checks = {
        "sample IDs are unique": data["sample_id"].is_unique,
        "texts are nonempty": data["text"].notna().all()
        and data["text"].str.strip().ne("").all(),
        "labels are exactly {0, 1}": set(data["label"].unique()) == {0, 1},
        "split names are valid": set(data["split"].unique()) == set(SPLITS),
    }

    question_split_counts = data.groupby("question_id")["split"].nunique()
    checks["each question occurs in one split"] = question_split_counts.eq(1).all()

    print("Structural checks")
    failed = False
    for name, value in checks.items():
        passed = bool(value)
        failed |= not passed
        print(f"{name}: [{'PASS' if passed else 'FAIL'}]")

    if failed:
        raise RuntimeError("A structural HC3 audit check failed.")


def duplicate_audit(data: pd.DataFrame, output_dir: Path) -> None:
    duplicate_mask = data.duplicated("text", keep=False)
    duplicates = data.loc[duplicate_mask].copy()
    duplicate_group_count = duplicates["text"].nunique()
    excess_duplicate_rows = len(data) - data["text"].nunique()

    print("\nExact-text duplicate audit")
    print(f"Total samples: {len(data):,}")
    print(f"Unique exact texts: {data['text'].nunique():,}")
    print(f"Duplicate text groups: {duplicate_group_count:,}")
    print(f"Samples belonging to duplicate groups: {len(duplicates):,}")
    print(f"Excess duplicate rows: {excess_duplicate_rows:,}")

    text_summary = (
        data.groupby("text", sort=False)
        .agg(
            occurrence_count=("sample_id", "size"),
            label_count=("label", "nunique"),
            question_count=("question_id", "nunique"),
            split_count=("split", "nunique"),
            domain_count=("domain", "nunique"),
            labels=("label_name", lambda values: "|".join(sorted(set(values)))),
            splits=("split", lambda values: "|".join(sorted(set(values)))),
            domains=("domain", lambda values: "|".join(sorted(set(values)))),
        )
        .reset_index()
    )
    duplicate_summary = text_summary.loc[text_summary["occurrence_count"] > 1].copy()
    duplicate_summary = duplicate_summary.sort_values(
        ["split_count", "occurrence_count"], ascending=False
    )

    conflicting = duplicate_summary.loc[duplicate_summary["label_count"] > 1]
    cross_question = duplicate_summary.loc[duplicate_summary["question_count"] > 1]
    cross_split = duplicate_summary.loc[duplicate_summary["split_count"] > 1]

    print(f"Duplicate texts with conflicting labels: {len(conflicting):,}")
    print(f"Duplicate texts appearing under multiple questions: {len(cross_question):,}")
    print(f"Duplicate texts appearing across splits: {len(cross_split):,}")

    pair_rows: list[dict[str, int | str]] = []
    split_texts = {
        split: set(data.loc[data["split"] == split, "text"]) for split in SPLITS
    }
    print("\nExact-text overlap by split pair")
    for first, second in combinations(SPLITS, 2):
        overlap = split_texts[first] & split_texts[second]
        pair_rows.append(
            {"split_1": first, "split_2": second, "shared_exact_texts": len(overlap)}
        )
        print(f"{first}-{second}: {len(overlap):,} shared exact texts")

    duplicate_summary.to_csv(output_dir / "hc3_duplicate_text_summary.csv", index=False)
    duplicates.sort_values(["text", "split", "sample_id"]).to_csv(
        output_dir / "hc3_duplicate_samples.csv", index=False
    )
    conflicting.to_csv(output_dir / "hc3_conflicting_label_texts.csv", index=False)
    cross_split.to_csv(output_dir / "hc3_cross_split_duplicate_texts.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(
        output_dir / "hc3_cross_split_overlap_counts.csv", index=False
    )


def length_audit(data: pd.DataFrame, output_dir: Path) -> None:
    measured = data.copy()
    measured["character_count"] = measured["text"].str.len()
    measured["word_count"] = measured["text"].str.findall(r"\S+").str.len()

    grouping_sets = {
        "overall": [],
        "by_class": ["label_name"],
        "by_split_and_class": ["split", "label_name"],
        "by_domain_and_class": ["domain", "label_name"],
    }
    summary_parts: list[pd.DataFrame] = []

    for grouping_name, group_columns in grouping_sets.items():
        if group_columns:
            grouped = measured.groupby(group_columns, observed=True)
            rows = []
            for keys, group in grouped:
                keys = keys if isinstance(keys, tuple) else (keys,)
                row = dict(zip(group_columns, keys))
                row.update(summarize_lengths(group))
                rows.append(row)
            summary = pd.DataFrame(rows)
        else:
            summary = pd.DataFrame([summarize_lengths(measured)])

        summary.insert(0, "grouping", grouping_name)
        summary_parts.append(summary)

    length_summary = pd.concat(summary_parts, ignore_index=True, sort=False)
    length_summary.to_csv(output_dir / "hc3_text_length_statistics.csv", index=False)

    print("\nWord-count summary by class")
    class_summary = length_summary.loc[length_summary["grouping"] == "by_class"]
    columns = [
        "label_name",
        "sample_count",
        "word_mean",
        "word_median",
        "word_p95",
        "word_max",
    ]
    print(class_summary[columns].to_string(index=False))


def summarize_lengths(group: pd.DataFrame) -> dict[str, float | int]:
    return {
        "sample_count": len(group),
        "word_mean": round(float(group["word_count"].mean()), 2),
        "word_std": round(float(group["word_count"].std()), 2),
        "word_min": int(group["word_count"].min()),
        "word_p25": float(group["word_count"].quantile(0.25)),
        "word_median": float(group["word_count"].median()),
        "word_p75": float(group["word_count"].quantile(0.75)),
        "word_p95": float(group["word_count"].quantile(0.95)),
        "word_max": int(group["word_count"].max()),
        "character_mean": round(float(group["character_count"].mean()), 2),
        "character_median": float(group["character_count"].median()),
        "character_p95": float(group["character_count"].quantile(0.95)),
        "character_max": int(group["character_count"].max()),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_splits(args.data_dir)
    structural_audit(data)
    duplicate_audit(data, args.output_dir)
    length_audit(data, args.output_dir)

    print(f"\nSaved audit tables to: {args.output_dir}")
    print("HC3 dataset audit: COMPLETE")
    print("Note: duplicate findings are diagnostic and require review.")


if __name__ == "__main__":
    main()
