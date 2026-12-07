"""Capitalization robustness (proposal: "controlled punctuation, capitalization, and spelling changes").

Frozen models; the HC3 test text is fully lowercased or fully uppercased. TF-IDF, the
sequence vocabulary and uncased DistilBERT all lowercase their input, so only the surface
model can change; this script measures it rather than assuming it.
Usage: python -m src.evaluation.evaluate_capitalization_robustness [--models ...]
Output: results/tables/capitalization_robustness.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.experiments.augmentation import transform
from src.experiments.detectors import ALL_MODELS, binary_metrics, get_device, load_frozen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = get_device(args.device)
    test = pd.read_parquet("data/processed/hc3_test.parquet")
    variants = {kind: test.assign(text=[transform(t, kind, s, 42) for t, s in zip(test.text, test.sample_id)]) for kind in ["lowercase", "uppercase"]}
    rows = []
    for m in args.models:
        try:
            scorer = load_frozen(m, device)
        except FileNotFoundError as error:
            print(f"skip {m}: {error}")
            continue
        base = scorer.predict(test)
        b = binary_metrics(test.label, base, scorer.threshold)
        for kind, frame in variants.items():
            p = scorer.predict(frame)
            r = binary_metrics(frame.label, p, scorer.threshold)
            rows.append({"model": m, "transformation": kind, "original_macro_f1": b["macro_f1"], "perturbed_macro_f1": r["macro_f1"],
                         "macro_f1_change": r["macro_f1"] - b["macro_f1"], "max_probability_change": float(abs(p - base).max()),
                         "prediction_flips": int(((p >= scorer.threshold) != (base >= scorer.threshold)).sum())})
            print(rows[-1])
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv("results/tables/capitalization_robustness.csv", index=False)


if __name__ == "__main__":
    main()
