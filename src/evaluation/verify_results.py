"""Verify the submitted data, results and checkpoints in one pass.

Checks
  1. HC3 counts, split sizes, frozen split-manifest SHA-256, zero question / text overlap.
  2. MAGE GPT-4 OOD counts and label inversion (MAGE 1 = human -> project 0 = human).
  3. Every metrics.json (HC3 test/validation, MAGE, robustness) recomputed from its predictions file.
  4. Headline numbers reported in the presentation (4 decimals).
  5. Checkpoints re-score 300 HC3 test texts to the saved probabilities (DistilBERT only if present).
Usage: python -m src.evaluation.verify_results [--skip-checkpoints]
Output: results/tables/verification_report.csv; exit code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments.detectors import ALL_MODELS, RESULT_DIR, binary_metrics, get_device, load_frozen

MANIFEST_SHA256 = "e8872cc801c6c87c42e6c643d6002740e5fb209136dc9712ab12436d77537d5e"
HEADLINE = {  # model: (HC3 Macro F1, HC3 AUROC, HC3 errors, MAGE Macro F1, MAGE AUROC)
    "distilbert": (0.9954, 0.9999, 49, 0.7366, 0.8828), "text_cnn": (0.9890, 0.9994, 116, 0.6089, 0.8144),
    "tfidf_lr": (0.9841, 0.9986, 167, 0.5627, 0.7865), "tfidf_mlp": (0.9828, 0.9986, 181, 0.5337, 0.7757),
    "bilstm": (0.9805, 0.9977, 205, 0.4974, 0.8003), "surface": (0.9548, 0.9899, 482, 0.6160, 0.6729),
    "vanilla_rnn": (0.9397, 0.9776, 640, 0.6279, 0.7881)}
MAGE_DIR = {"distilbert": "results/distilbert/mage_transfer", "surface": "results/mage_transfer/surface_only",
            **{m: f"results/mage_transfer/{RESULT_DIR[m]}" for m in ["tfidf_lr", "tfidf_mlp", "text_cnn", "vanilla_rnn", "bilstm"]}}

rows: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    rows.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def recompute(folder: Path) -> dict:
    pred = pd.read_parquet(folder / "predictions.parquet")
    meta = json.loads((folder / "metrics.json").read_text())
    thr = float(meta["threshold"])
    m = binary_metrics(pred.true_label, pred.ai_probability, thr)
    same = abs(m["macro_f1"] - meta["macro_f1"]) < 1e-9 and abs(m["auroc"] - meta["auroc"]) < 1e-9
    same &= np.array_equal(pred.predicted_label.to_numpy(), (pred.ai_probability.to_numpy() >= thr).astype(int))
    check(f"metrics recomputed: {folder}", bool(same), f"macro_f1={m['macro_f1']:.4f}")
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-checkpoints", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    flat = pd.read_parquet("data/processed/hc3_flat.parquet")
    dedup = pd.read_parquet("data/processed/hc3_deduplicated.parquet")
    check("HC3 flattened samples = 85,431", len(flat) == 85431, str(len(flat)))
    check("HC3 unique samples = 79,331 (53,086 H / 26,245 AI)", len(dedup) == 79331 and int((dedup.label == 0).sum()) == 53086)
    splits = {s: pd.read_parquet(f"data/processed/hc3_{s}.parquet") for s in ["train", "validation", "test"]}
    check("split sizes 55,498 / 11,930 / 11,903", [len(splits[s]) for s in splits] == [55498, 11930, 11903])
    sha = hashlib.sha256(Path("data/processed/hc3_split_manifest.csv").read_bytes()).hexdigest()
    check("split manifest SHA-256", sha == MANIFEST_SHA256, sha[:16])
    q = [set(v.question_id) for v in splits.values()]
    t = [set(v.text) for v in splits.values()]
    check("zero question overlap across splits", not (q[0] & q[1] or q[0] & q[2] or q[1] & q[2]))
    check("zero exact-text overlap across splits", not (t[0] & t[1] or t[0] & t[2] or t[1] & t[2]))
    mage = pd.read_parquet("data/processed/mage_ood_gpt_test.parquet")
    check("MAGE GPT-4 OOD 1,562 = 762 H / 800 AI", len(mage) == 1562 and int((mage.label == 1).sum()) == 800)
    check("MAGE label inversion", bool((mage.label == 1 - mage.mage_original_label).all()))
    check("MAGE has no exact overlap with HC3", not (set(mage.text) & set(dedup.text)))

    for model in ALL_MODELS:
        hc = recompute(Path(f"results/{RESULT_DIR[model]}/hc3_test"))
        recompute(Path(f"results/{RESULT_DIR[model]}/hc3_validation"))
        mg = recompute(Path(MAGE_DIR[model]))
        exp = HEADLINE[model]
        got = (round(hc["macro_f1"], 4), round(hc["auroc"], 4), hc["errors"], round(mg["macro_f1"], 4), round(mg["auroc"], 4))
        check(f"headline numbers: {model}", got == exp, f"{got}")
        vt = json.loads(Path(f"results/{RESULT_DIR[model]}/hc3_validation/metrics.json").read_text())["threshold"]
        mt = json.loads((Path(MAGE_DIR[model]) / "metrics.json").read_text())["threshold"]
        tt = json.loads(Path(f"results/{RESULT_DIR[model]}/hc3_test/metrics.json").read_text())["threshold"]
        check(f"threshold frozen (validation = test = MAGE): {model}", vt == tt == mt, f"{tt}")
    for folder in sorted(Path("results/content_robustness").glob("*/*")) + sorted(Path("results/formatting_robustness").glob("*")):
        if (folder / "predictions.parquet").exists():
            recompute(folder)
    boot = pd.read_csv("results/tables/bootstrap_confidence_intervals.csv")
    check("bootstrap CIs: 10,000 question resamples", bool((boot.bootstrap_iterations == 10000).all() and (boot.bootstrap_unit == "question_id").all()))

    if not args.skip_checkpoints:
        device = get_device(args.device)
        test = splits["test"]
        idx = np.sort(np.random.default_rng(42).choice(len(test), 300, replace=False))
        for model in ALL_MODELS:
            try:
                scorer = load_frozen(model, device)
            except FileNotFoundError as error:
                check(f"checkpoint present: {model}", model == "distilbert", f"(optional) {error}" if model == "distilbert" else str(error))
                continue
            saved = pd.read_parquet(f"results/{RESULT_DIR[model]}/hc3_test/predictions.parquet").ai_probability.to_numpy()[idx]
            new = scorer.predict(test.iloc[idx])
            diff = float(np.abs(new - saved).max())
            flips = int(((new >= scorer.threshold) != (saved >= scorer.threshold)).sum())
            ok = diff < 1e-3 or (diff < 1e-2 and flips == 0)
            note = "" if diff < 1e-3 else " (within cross-hardware tolerance)" if ok else ""
            check(f"checkpoint reproduces saved predictions: {model}", ok, f"max diff {diff:.1e}, label flips {flips}/300{note}")

    Path("results/tables").mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame(rows)
    report.to_csv("results/tables/verification_report.csv", index=False)
    fails = int((report.status == "FAIL").sum())
    print(f"\n{len(report) - fails} passed, {fails} failed -> results/tables/verification_report.csv")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
