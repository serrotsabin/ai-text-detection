"""DistilBERT test-time perturbations, same frozen protocol as the compact-model study.

Requires the fine-tuned checkpoint in checkpoints/distilbert/. Texts a transformation leaves
unchanged reuse the saved original probability (deterministic eval mode); a 300-text check
first confirms the checkpoint reproduces the saved predictions.

Usage: python -m src.evaluation.evaluate_distilbert_robustness [--force]
Outputs: results/content_robustness/{punctuation_removed,typo_swap_5pct}/distilbert/,
         results/formatting_robustness/distilbert/, results/tables/distilbert_robustness_summary.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.evaluator import evaluate_and_save
from src.experiments.augmentation import perturb_test
from src.experiments.detectors import binary_metrics, get_device, load_frozen

VARIANTS = {"punctuation_removed": ("punctuation", "results/content_robustness/punctuation_removed/distilbert"),
            "typo_swap_5pct": ("typo", "results/content_robustness/typo_swap_5pct/distilbert"),
            "spacing_normalized": ("spacing", "results/formatting_robustness/distilbert")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    summary = Path("results/tables/distilbert_robustness_summary.csv")
    if summary.exists() and not args.force:
        print(f"{summary} exists; use --force to recompute")
        print(pd.read_csv(summary)[["transformation", "original_macro_f1", "perturbed_macro_f1", "macro_f1_change"]].round(4).to_string(index=False))
        return
    scorer = load_frozen("distilbert", get_device(args.device))
    test = pd.read_parquet("data/processed/hc3_test.parquet")
    saved = pd.read_parquet("results/distilbert/hc3_test/predictions.parquet")
    assert list(saved.sample_id) == list(test.sample_id)
    p0 = saved.ai_probability.to_numpy()
    idx = np.sort(np.random.default_rng(42).choice(len(test), 300, replace=False))
    diff = np.abs(scorer.predict(test.iloc[idx]) - p0[idx]).max()
    print(f"Checkpoint check on 300 texts: max |p - saved| = {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("The DistilBERT checkpoint does not reproduce the saved predictions; check checkpoints/distilbert/.")
    base = binary_metrics(test.label, p0, scorer.threshold)
    rows = []
    for name, (kind, out) in VARIANTS.items():
        frame = perturb_test(test, kind)
        changed = (frame.text != test.text).to_numpy()
        p = p0.copy()
        p[changed] = scorer.predict(frame[changed])
        evaluate_and_save(y_true=test.label, ai_probabilities=p, metadata=test[["sample_id", "question_id", "domain"]], output_dir=out,
                          model_name="distilbert", dataset_name=f"HC3 test ({name})", split_name="test", threshold=scorer.threshold, seed=42,
                          extra_run_information={"transformation": name, "retrained": False, "threshold_retuned": False,
                                                 "changed_sample_count": int(changed.sum())})
        r = binary_metrics(test.label, p, scorer.threshold)
        rows.append({"transformation": name, "model": "distilbert", "threshold": scorer.threshold, "changed_sample_count": int(changed.sum()),
                     "prediction_flip_count": int(((p >= scorer.threshold) != (p0 >= scorer.threshold)).sum()),
                     "original_macro_f1": base["macro_f1"], "perturbed_macro_f1": r["macro_f1"], "macro_f1_change": r["macro_f1"] - base["macro_f1"],
                     "original_auroc": base["auroc"], "perturbed_auroc": r["auroc"], "auroc_change": r["auroc"] - base["auroc"],
                     "human_recall_change": r["human_recall"] - base["human_recall"], "ai_recall_change": r["ai_recall"] - base["ai_recall"],
                     "perturbed_error_count": r["errors"]})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(summary, index=False)


if __name__ == "__main__":
    main()
