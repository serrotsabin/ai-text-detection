"""Remove exact-text duplicates from flattened HC3 data.

One deterministic representative (the smallest sample_id) is retained for each
exact text. Removed rows are recorded for reproducibility. The script refuses
to continue if an identical text has conflicting human/AI labels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/hc3_flat.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/hc3_deduplicated.parquet"),
    )
    parser.add_argument(
        "--removed-report",
        type=Path,
        default=Path("results/tables/data_audit/hc3_removed_duplicates.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise FileNotFoundError(
            f"Input not found: {args.input}. Run prepare_hc3.py first."
        )

    print(f"Reading flattened HC3 dataset from: {args.input}")
    data = pd.read_parquet(args.input)

    required = {
        "sample_id",
        "question_id",
        "domain",
        "text",
        "label",
        "label_name",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if data["text"].isna().any() or data["text"].str.strip().eq("").any():
        raise ValueError("Input contains missing or empty texts.")
    if not data["sample_id"].is_unique:
        raise ValueError("Input sample_id values are not unique.")

    label_counts = data.groupby("text", sort=False)["label"].nunique()
    conflicting_texts = label_counts.loc[label_counts > 1].index
    if len(conflicting_texts):
        conflict_path = args.removed_report.with_name(
            "hc3_conflicting_label_duplicates.csv"
        )
        conflict_path.parent.mkdir(parents=True, exist_ok=True)
        data.loc[data["text"].isin(conflicting_texts)].sort_values(
            ["text", "sample_id"]
        ).to_csv(conflict_path, index=False)
        raise RuntimeError(
            f"Found {len(conflicting_texts):,} identical texts with conflicting "
            f"labels. Review {conflict_path}."
        )

    # Sorting makes representative selection independent of input row order.
    ordered = data.sort_values("sample_id").reset_index(drop=True)
    kept = ordered.drop_duplicates(subset="text", keep="first").copy()

    representative_map = kept[["text", "sample_id"]].rename(
        columns={"sample_id": "kept_sample_id"}
    )
    removed = ordered.loc[ordered.duplicated(subset="text", keep="first")].copy()
    removed = removed.merge(
        representative_map,
        on="text",
        how="left",
        validate="many_to_one",
    )

    original_count = len(data)
    kept_count = len(kept)
    removed_count = len(removed)

    checks = {
        "count reconciliation": original_count == kept_count + removed_count,
        "retained texts are unique": kept["text"].is_unique,
        "retained sample IDs are unique": kept["sample_id"].is_unique,
        "removed rows have representatives": removed["kept_sample_id"].notna().all(),
        "labels remain exactly {0, 1}": set(kept["label"].unique()) == {0, 1},
    }

    print("\nDeduplication checks")
    failed = False
    for name, value in checks.items():
        passed = bool(value)
        failed |= not passed
        print(f"{name}: [{'PASS' if passed else 'FAIL'}]")

    if failed:
        raise RuntimeError("HC3 deduplication audit failed.")

    before_class = data["label_name"].value_counts().rename("before")
    after_class = kept["label_name"].value_counts().rename("after")
    class_table = pd.concat([before_class, after_class], axis=1).fillna(0).astype(int)
    class_table["removed"] = class_table["before"] - class_table["after"]

    before_domain = data["domain"].value_counts().rename("before")
    after_domain = kept["domain"].value_counts().rename("after")
    domain_table = pd.concat([before_domain, after_domain], axis=1).fillna(0).astype(int)
    domain_table["removed"] = domain_table["before"] - domain_table["after"]

    print("\nCounts")
    print(f"Original samples: {original_count:,}")
    print(f"Unique retained samples: {kept_count:,}")
    print(f"Removed exact duplicates: {removed_count:,}")

    print("\nClass counts before and after")
    print(class_table.to_string())

    print("\nDomain counts before and after")
    print(domain_table.to_string())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.removed_report.parent.mkdir(parents=True, exist_ok=True)

    # Restore a natural source order for later inspection and splitting.
    sort_columns = [
        column
        for column in ("source_row", "label", "answer_index", "sample_id")
        if column in kept.columns
    ]
    kept = kept.sort_values(sort_columns).reset_index(drop=True)
    kept.to_parquet(args.output, index=False)
    removed.sort_values(["kept_sample_id", "sample_id"]).to_csv(
        args.removed_report, index=False
    )

    print(f"\nSaved deduplicated HC3 data to: {args.output}")
    print(f"Saved removed-row report to: {args.removed_report}")
    print("HC3 exact-text deduplication: PASS")


if __name__ == "__main__":
    main()
