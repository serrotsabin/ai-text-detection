"""Broader MAGE evaluation (check-in "next step"): frozen HC3 models on more MAGE subsets.

Run ``python -m src.data.prepare_mage_broader`` first. Every model, vectorizer, vocabulary
and threshold stays frozen from HC3: no MAGE training and no threshold retuning.

Evaluated subsets (whichever exist in data/processed/):
  mage_ood_gpt4             data/processed/mage_ood_gpt_test.parquet   (main study, 1,562 texts)
  mage_ood_gpt4_paraphrased data/processed/mage_ood_gpt_para.parquet
  mage_main_test            data/processed/mage_main_test.parquet      (~60k texts, 10 domains, 27 generators)

Usage
-----
python -m src.experiments.mage_broader                       # all 7 models (DistilBERT if its checkpoint exists)
python -m src.experiments.mage_broader --include-augmented   # also the augmentation-trained models
python -m src.experiments.mage_broader --main-test-sample 12000   # stratified sample of the main test (faster)
Outputs
  results/mage_broader/<subset>/<model>/predictions.parquet
  results/tables/mage_broader_summary.csv       one row per model x subset
  results/tables/mage_broader_by_domain.csv     main test: Macro F1 / AUROC per MAGE domain
  results/tables/mage_broader_by_generator.csv  main test: AI recall per generator family
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.experiments.detectors import ALL_MODELS, DISPLAY, binary_metrics, get_device, load_frozen, load_scorer_dir

SUBSETS = {"mage_ood_gpt4": "data/processed/mage_ood_gpt_test.parquet",
           "mage_ood_gpt4_paraphrased": "data/processed/mage_ood_gpt_para.parquet",
           "mage_main_test": "data/processed/mage_main_test.parquet"}


def stratified_sample(frame: pd.DataFrame, n: int) -> pd.DataFrame:
    if n >= len(frame) or "src" not in frame:
        return frame
    frac = n / len(frame)
    parts = [g.sample(max(1, round(len(g) * frac)), random_state=42) for _, g in frame.groupby("src")]
    return pd.concat(parts).sort_values("sample_id").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--include-augmented", action="store_true")
    ap.add_argument("--main-test-sample", type=int, default=None)
    ap.add_argument("--out-root", default=".")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = get_device(args.device)
    root = Path(args.out_root)

    data = {}
    for name, path in SUBSETS.items():
        if Path(path).exists():
            frame = pd.read_parquet(path)
            if name == "mage_main_test" and args.main_test_sample:
                frame = stratified_sample(frame, args.main_test_sample)
            data[name] = frame
            print(f"{name}: {len(frame):,} texts ({(frame.label == 0).sum():,} human / {(frame.label == 1).sum():,} AI)")
        else:
            print(f"{name}: not found ({path}); run python -m src.data.prepare_mage_broader")

    scorers = []
    for m in args.models:
        try:
            scorers.append((m, "frozen", lambda m=m: load_frozen(m, device)))
        except Exception as error:  # noqa: BLE001
            print(f"skip {m}: {error}")
    if args.include_augmented:
        for d in sorted(Path(root / "checkpoints/augmentation").glob("*/*")):
            kind = d.name
            scorers.append((kind, f"augmented_{d.parent.name}", lambda kind=kind, d=d: load_scorer_dir(kind, d, device)))

    rows, dom_rows, gen_rows = [], [], []
    for model, variant, loader in scorers:
        try:
            scorer = loader()
        except FileNotFoundError as error:
            print(f"skip {model} ({variant}): {error}")
            continue
        for name, frame in data.items():
            t = time.time()
            p = scorer.predict(frame)
            secs = time.time() - t
            out = root / f"results/mage_broader/{name}/{model}" / ("" if variant == "frozen" else variant)
            out.mkdir(parents=True, exist_ok=True)
            pred = frame.drop(columns=["text"]).assign(ai_probability=p, predicted_label=(p >= scorer.threshold).astype(int))
            pred.to_parquet(out / "predictions.parquet", index=False)
            m = binary_metrics(frame.label, p, scorer.threshold)
            rows.append({"model": model, "variant": variant, "subset": name, "threshold": scorer.threshold, "inference_seconds": secs, **m})
            print(f"{DISPLAY[model]:12s} {variant:22s} {name:26s} Macro F1 {m['macro_f1']:.4f}  AUROC {m['auroc']:.4f}  "
                  f"human rec {m['human_recall']:.3f}  AI rec {m['ai_recall']:.3f}  ({secs:.0f}s)", flush=True)
            if "mage_domain" in frame:
                for dom, g in frame.assign(p=p).groupby("mage_domain"):
                    if g.label.nunique() == 2:
                        dm = binary_metrics(g.label, g.p, scorer.threshold)
                        dom_rows.append({"model": model, "variant": variant, "subset": name, "mage_domain": dom, **dm})
                ai = frame.assign(p=p)
                ai = ai[ai.label == 1]
                for fam, g in ai.groupby("generator_family"):
                    gen_rows.append({"model": model, "variant": variant, "subset": name, "generator_family": fam, "n_ai": len(g),
                                     "ai_recall": float((g.p >= scorer.threshold).mean()), "mean_ai_probability": float(g.p.mean())})
        del scorer

    tables = root / "results/tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tables / "mage_broader_summary.csv", index=False)
    if dom_rows:
        pd.DataFrame(dom_rows).to_csv(tables / "mage_broader_by_domain.csv", index=False)
        pd.DataFrame(gen_rows).to_csv(tables / "mage_broader_by_generator.csv", index=False)
    if rows:
        s = pd.DataFrame(rows)
        print("\nMacro F1 by subset:\n" + s.pivot_table(index=["model", "variant"], columns="subset", values="macro_f1").round(4).to_string())
    print("Broader MAGE evaluation: COMPLETE")


if __name__ == "__main__":
    main()
