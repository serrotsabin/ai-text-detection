"""Augmentation training (proposal: "text augmentation training on the strongest lightweight model").

Protocol
--------
* Training data = HC3 train + one augmented copy of every training text. Each copy gets
  one of spacing normalization, punctuation removal, or 5% adjacent-character swaps
  (chosen per text by hash; typo seed 2027, different from the test seed 42).
* Selection data = HC3 validation + one augmented copy of each validation text (typo seed
  2028). Epoch, hyperparameters and threshold are chosen there. No test text is used.
* Vectorizers / vocabularies are refit on the augmented training text.
* Evaluation: clean HC3 test, the three test perturbations of the robustness study
  (identical functions, typo seed 42), and the MAGE sets that exist locally.
  Every augmented model is compared with the frozen non-augmented model on the same sets.

Optional ``--leave-out <kind>`` trains without one augmentation type so that type is
unseen at test time (a stricter robustness test).

Usage
-----
python -m src.experiments.augmentation_training                       # surface, tfidf_lr, text_cnn
python -m src.experiments.augmentation_training --models text_cnn bilstm
python -m src.experiments.augmentation_training --leave-out punctuation
Outputs: checkpoints/augmentation/<run>/<model>/, results/augmentation/<run>/<model>/,
results/tables/augmentation_summary.csv, results/augmentation/progress_log.md
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import pandas as pd

from src.experiments.augmentation import AUGMENTATIONS, VALIDATION_TYPO_SEED, augment_frame, perturb_test
from src.experiments.detectors import (DISPLAY, binary_metrics, get_device, load_frozen, load_hc3,
                                       load_scorer_dir, train_detector)

MAGE_SETS = {"mage_ood_gpt4": "data/processed/mage_ood_gpt_test.parquet",
             "mage_ood_gpt4_paraphrased": "data/processed/mage_ood_gpt_para.parquet"}


def evaluation_sets(test: pd.DataFrame) -> dict[str, pd.DataFrame]:
    sets = {"hc3_test_clean": test}
    for kind, name in [("spacing", "hc3_test_spacing_normalized"), ("punctuation", "hc3_test_punctuation_removed"),
                       ("typo", "hc3_test_typo_swap_5pct")]:
        sets[name] = perturb_test(test, kind)
    for name, path in MAGE_SETS.items():
        if Path(path).exists():
            sets[name] = pd.read_parquet(path)
    return sets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["surface", "tfidf_lr", "text_cnn"],
                    choices=["surface", "tfidf_lr", "tfidf_mlp", "text_cnn", "vanilla_rnn", "bilstm"])
    ap.add_argument("--leave-out", choices=list(AUGMENTATIONS), default=None)
    ap.add_argument("--out-root", default=".")
    ap.add_argument("--max-epochs", type=int, default=None, help="quick checks only")
    ap.add_argument("--subsample", type=int, default=None, help="quick checks only: rows per split")
    ap.add_argument("--force", action="store_true", help="retrain even if a saved model exists")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    root = Path(args.out_root)
    kinds = tuple(k for k in AUGMENTATIONS if k != args.leave_out)
    run = "all_three" if args.leave_out is None else f"without_{args.leave_out}"
    hc3 = load_hc3()
    if args.subsample:
        hc3 = {k: v.sample(min(args.subsample, len(v)), random_state=42).reset_index(drop=True) for k, v in hc3.items()}
    train_aug = augment_frame(hc3["train"], kinds, salt="train")
    val_aug = augment_frame(hc3["validation"], kinds, seed=VALIDATION_TYPO_SEED, salt="validation")
    sets = evaluation_sets(hc3["test"])
    print(f"Device {device}; run '{run}' with augmentations {kinds}")
    print(f"Train {len(hc3['train']):,} -> {len(train_aug):,}; validation {len(hc3['validation']):,} -> {len(val_aug):,}")
    print("Evaluation sets: " + ", ".join(f"{k} ({len(v):,})" for k, v in sets.items()))

    summary_path = root / "results/tables/augmentation_summary.csv"
    log_path = root / "results/augmentation/progress_log.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    for model in args.models:
        ck_dir = root / f"checkpoints/augmentation/{run}/{model}"
        res_dir = root / f"results/augmentation/{run}/{model}"
        if (ck_dir / "scorer_info.json").exists() and not args.force:
            print(f"\n=== {model}: loading saved augmented model from {ck_dir}")
            augmented = load_scorer_dir(model, ck_dir, device)
            info = json.loads((ck_dir / "scorer_info.json").read_text())["info"]
        else:
            print(f"\n=== {model}: training on augmented data")
            augmented = train_detector(model, train_aug, val_aug, device, max_epochs=args.max_epochs)
            augmented.save(ck_dir)
            info = augmented.info
        baseline = load_frozen(model, device)
        res_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for set_name, frame in sets.items():
            for variant, scorer in [("baseline", baseline), ("augmented", augmented)]:
                p = scorer.predict(frame)
                m = binary_metrics(frame["label"], p, scorer.threshold)
                rows.append({"run": run, "model": model, "variant": variant, "eval_set": set_name, "threshold": scorer.threshold, **m})
                if variant == "augmented":
                    pd.DataFrame({"sample_id": frame["sample_id"], "true_label": frame["label"], "ai_probability": p,
                                  "predicted_label": (p >= scorer.threshold).astype(int)}).to_parquet(res_dir / f"{set_name}_predictions.parquet", index=False)
        df = pd.DataFrame(rows)
        (res_dir / "metrics.json").write_text(json.dumps({"run": run, "augmentations": kinds, "training_info": info,
                                                          "rows": rows}, indent=1, default=str))
        old = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
        if len(old):
            old = old[~((old["run"] == run) & (old["model"] == model))]
        pd.concat([old, df], ignore_index=True).to_csv(summary_path, index=False)

        piv = df.pivot_table(index="eval_set", columns="variant", values="macro_f1").reindex(list(sets))
        with open(log_path, "a") as f:
            f.write(f"\n### {DISPLAY[model]} — augmentation run `{run}` ({datetime.datetime.now():%Y-%m-%d %H:%M})\n\n"
                    f"- Training: {len(train_aug):,} texts (augmentations {', '.join(kinds)}); threshold {augmented.threshold:.2f}; info {info}\n\n"
                    "| Evaluation set | Baseline Macro F1 | Augmented Macro F1 | Change |\n|---|---:|---:|---:|\n")
            for s, r in piv.iterrows():
                f.write(f"| {s} | {r['baseline']:.4f} | {r['augmented']:.4f} | {r['augmented'] - r['baseline']:+.4f} |\n")
        print(piv.assign(change=piv["augmented"] - piv["baseline"]).round(4).to_string())


if __name__ == "__main__":
    main()
