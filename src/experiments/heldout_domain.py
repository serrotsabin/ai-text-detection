"""Held-out-domain (leave-one-domain-out) test — proposal experiment 02.

For each HC3 domain D:
  * train on the frozen TRAIN rows of the other four domains (features / vocabulary fit there only);
  * choose epoch, hyperparameters and threshold on the frozen VALIDATION rows of the other four domains;
  * test on D's TEST rows (primary; same texts as the in-domain model's per-domain score),
    on ALL rows of D (secondary, larger n) and on the source domains' TEST rows (sanity check).
No text or question from D is used for anything but testing (asserted per fold).

Usage
-----
python -m src.experiments.heldout_domain                                   # surface tfidf_lr tfidf_mlp text_cnn
python -m src.experiments.heldout_domain --models vanilla_rnn bilstm      # slower recurrent models
python -m src.experiments.heldout_domain --models distilbert               # 5 DistilBERT fine-tunes (GPU / long on a Mac)
Folds whose results already exist are skipped unless --force.
Outputs (written after EVERY fold):
  checkpoints/heldout_domain/<model>/<domain>/
  results/heldout_domain/<model>/<domain>/{metrics.json, predictions.parquet, fold_details.json, ...}
  results/tables/heldout_domain_summary.csv
  results/heldout_domain/progress_log.md
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from src.evaluation.evaluator import evaluate_and_save
from src.experiments.detectors import DISPLAY, RESULT_DIR, binary_metrics, get_device, load_hc3, train_detector

DOMAINS = ["reddit_eli5", "finance", "open_qa", "medicine", "wiki_csai"]


def fold_frames(hc3: dict[str, pd.DataFrame], domain: str):
    tr = hc3["train"][hc3["train"].domain != domain].reset_index(drop=True)
    va = hc3["validation"][hc3["validation"].domain != domain].reset_index(drop=True)
    tgt_test = hc3["test"][hc3["test"].domain == domain].reset_index(drop=True)
    tgt_all = pd.concat([hc3[s][hc3[s].domain == domain] for s in ["train", "validation", "test"]], ignore_index=True)
    src_test = hc3["test"][hc3["test"].domain != domain].reset_index(drop=True)
    assert not set(tr.question_id) & set(tgt_all.question_id), "question leakage"
    assert not set(tr.text) & set(tgt_all.text), "text leakage"
    assert not set(va.text) & set(tgt_all.text), "validation text leakage"
    return tr, va, tgt_test, tgt_all, src_test


def in_domain_reference(model: str, domain: str) -> dict[str, float]:
    pred = pd.read_parquet(f"results/{RESULT_DIR[model]}/hc3_test/predictions.parquet")
    thr = json.loads(Path(f"results/{RESULT_DIR[model]}/hc3_test/metrics.json").read_text())["threshold"]
    ref = pred[pred.domain == domain]
    return binary_metrics(ref.true_label, ref.ai_probability, thr)


def run_distilbert_fold(domain: str, config: str) -> tuple[pd.DataFrame, float, dict]:
    out = Path(f"results/distilbert_heldout_{domain}/hc3_test")
    if not (out / "predictions.parquet").exists():
        cmd = [sys.executable, "-m", "src.training.train_distilbert_heldout", "--config", config, "--holdout-domain", domain]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    pred = pd.read_parquet(out / "predictions.parquet")
    meta = json.loads((out / "metrics.json").read_text())
    return pred, float(meta["threshold"]), {"config": config, "checkpoint": f"checkpoints/distilbert_heldout_{domain}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["surface", "tfidf_lr", "tfidf_mlp", "text_cnn"],
                    choices=["surface", "tfidf_lr", "tfidf_mlp", "text_cnn", "vanilla_rnn", "bilstm", "distilbert"])
    ap.add_argument("--domains", nargs="+", default=DOMAINS, choices=DOMAINS)
    ap.add_argument("--out-root", default=".")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None, help="quick checks only")
    ap.add_argument("--subsample", type=int, default=None, help="quick checks only: rows per split")
    ap.add_argument("--distilbert-config", default="configs/distilbert.yaml")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    root = Path(args.out_root)
    hc3 = load_hc3()
    if args.subsample:
        hc3 = {k: pd.concat([g.sample(min(len(g), args.subsample // 5), random_state=42) for _, g in v.groupby("domain")], ignore_index=True)
               for k, v in hc3.items()}
    summary_path = root / "results/tables/heldout_domain_summary.csv"
    log_path = root / "results/heldout_domain/progress_log.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    for model in args.models:
        for D in args.domains:
            res_dir = root / f"results/heldout_domain/{model}/{D}"
            if (res_dir / "fold_details.json").exists() and not args.force:
                print(f"skip {model}/{D}: results exist (use --force to rerun)")
                continue
            t0 = time.time()
            tr, va, tgt_test, tgt_all, src_test = fold_frames(hc3, D)
            print(f"\n=== {model} | held out: {D} | source train {len(tr):,} | source val {len(va):,} | target test {len(tgt_test):,}", flush=True)
            res_dir.mkdir(parents=True, exist_ok=True)
            if model == "distilbert":
                pred, thr, info = run_distilbert_fold(D, args.distilbert_config)
                p_tt = pred.set_index("sample_id").loc[tgt_test.sample_id, "ai_probability"].to_numpy()
                extra = {}
            else:
                scorer = train_detector(model, tr, va, device, max_epochs=args.max_epochs)
                scorer.save(root / f"checkpoints/heldout_domain/{model}/{D}")
                thr, info = scorer.threshold, scorer.info
                p_tt = scorer.predict(tgt_test)
                p_ta, p_st, p_va = scorer.predict(tgt_all), scorer.predict(src_test), scorer.predict(va)
                extra = {"target_all": binary_metrics(tgt_all.label, p_ta, thr), "source_test": binary_metrics(src_test.label, p_st, thr),
                         "source_validation": binary_metrics(va.label, p_va, thr)}
                pd.DataFrame({"sample_id": tgt_all.sample_id, "split": tgt_all.split, "true_label": tgt_all.label, "ai_probability": p_ta,
                              "predicted_label": (p_ta >= thr).astype(int)}).to_parquet(res_dir / "target_all_predictions.parquet", index=False)
            evaluate_and_save(y_true=tgt_test.label, ai_probabilities=p_tt, metadata=tgt_test[["sample_id", "question_id", "domain"]],
                              output_dir=res_dir, model_name=f"{model}_heldout_{D}", dataset_name=f"HC3 test, held-out domain {D}",
                              split_name="test", threshold=thr, seed=42,
                              extra_run_information={"held_out_domain": D, "selection": "source-domain validation only", "fold_config": info})
            tgt = binary_metrics(tgt_test.label, p_tt, thr)
            ref = in_domain_reference(model, D) if not args.subsample else tgt
            row = {"model": model, "held_out_domain": D, "source_train": len(tr), "source_validation": len(va),
                   "target_test_n": len(tgt_test), "target_all_n": len(tgt_all), "threshold": thr,
                   "in_domain_ref_macro_f1": ref["macro_f1"], "in_domain_ref_auroc": ref["auroc"]}
            row.update({f"target_test_{k}": v for k, v in tgt.items()})
            for tag, m in extra.items():
                row.update({f"{tag}_{k}": v for k, v in m.items()})
            row["source_val_macro_f1"] = extra.get("source_validation", {}).get("macro_f1")
            row["macro_f1_drop_vs_in_domain"] = row["target_test_macro_f1"] - row["in_domain_ref_macro_f1"]
            row["fold_seconds"] = time.time() - t0
            (res_dir / "fold_details.json").write_text(json.dumps({"row": row, "fold_config": info}, indent=1, default=str))

            s = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
            if len(s):
                s = s[~((s.model == model) & (s.held_out_domain == D))]
            pd.concat([s, pd.DataFrame([row])], ignore_index=True).to_csv(summary_path, index=False)
            with open(log_path, "a") as f:
                f.write(f"\n### {DISPLAY[model]} — held out `{D}` ({datetime.datetime.now():%Y-%m-%d %H:%M})\n\n"
                        f"- Source: {len(tr):,} train / {len(va):,} validation texts; threshold {thr:.2f}; config {info}\n"
                        f"- **Held-out {D} test (n={len(tgt_test):,}): Macro F1 {row['target_test_macro_f1']:.4f} vs in-domain "
                        f"{row['in_domain_ref_macro_f1']:.4f} (change {row['macro_f1_drop_vs_in_domain']:+.4f}); AUROC {row['target_test_auroc']:.4f}; "
                        f"human recall {row['target_test_human_recall']:.3f}, AI recall {row['target_test_ai_recall']:.3f}**\n"
                        f"- Fold time {row['fold_seconds']:.0f} s\n")
            print(f"--> {model}/{D}: held-out Macro F1 {row['target_test_macro_f1']:.4f} (in-domain {row['in_domain_ref_macro_f1']:.4f}), "
                  f"AUROC {row['target_test_auroc']:.4f} [{row['fold_seconds']:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
