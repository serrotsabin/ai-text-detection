"""Assemble results/FINAL_SUMMARY.md from every results table that exists.

Usage: python -m src.reporting.final_report
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import pandas as pd

from src.experiments.detectors import DISPLAY, RESULT_DIR

T = Path("results/tables")
ALIAS = {"surface_only": "surface", "logistic_regression": "tfidf_lr", "surface_baseline": "surface"}
ORDER = ["distilbert", "text_cnn", "tfidf_lr", "tfidf_mlp", "bilstm", "surface", "vanilla_rnn"]


def md(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else format(v, floatfmt))
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))


def key(m: str) -> str:
    return ALIAS.get(m, m)


def section_main() -> str:
    rows = []
    ci = pd.read_csv(T / "bootstrap_confidence_intervals.csv").assign(k=lambda d: d.model.map(key)).set_index("k")
    eff = pd.read_csv(T / "end_to_end_efficiency.csv").assign(k=lambda d: d.model.map(key)).set_index("k")
    for m in ORDER:
        t = json.loads(Path(f"results/{RESULT_DIR[m]}/hc3_test/metrics.json").read_text())
        rows.append({"Model": DISPLAY[m], "Macro F1": t["macro_f1"], "95% CI": f"{ci.loc[m, 'ci_95_lower']:.4f}–{ci.loc[m, 'ci_95_upper']:.4f}",
                     "AUROC": t["auroc"], "Accuracy": t["accuracy"], "Errors": t["human_predicted_as_ai"] + t["ai_predicted_as_human"],
                     "Median s (Mac)": eff.loc[m, "median_seconds"], "Parameters": f"{int(eff.loc[m, 'parameter_count']):,}"})
    return "## HC3 held-out test (main study)\n\n" + md(pd.DataFrame(rows))


def section_mage() -> str:
    s = pd.read_csv(T / "mage_transfer_summary.csv").assign(k=lambda d: d.model.map(key)).set_index("k")
    d = json.loads(Path("results/distilbert/mage_transfer/metrics.json").read_text())
    rows = [{"Model": "DistilBERT", "Macro F1": d["macro_f1"], "AUROC": d["auroc"], "Human recall": d["human_recall"], "AI recall": d["ai_recall"]}]
    for m in ORDER[1:]:
        rows.append({"Model": DISPLAY[m], "Macro F1": s.loc[m, "macro_f1"], "AUROC": s.loc[m, "auroc"],
                     "Human recall": s.loc[m, "human_recall"], "AI recall": s.loc[m, "ai_recall"]})
    out = "## MAGE GPT-4 unseen-domain test (zero-shot, frozen thresholds)\n\n" + md(pd.DataFrame(rows))
    p = T / "mage_broader_summary.csv"
    if p.exists():
        b = pd.read_csv(p)
        piv = b.pivot_table(index=["model", "variant"], columns="subset", values="macro_f1").reset_index()
        piv["model"] = piv["model"].map(lambda m: DISPLAY.get(m, m))
        out += "\n### Broader MAGE subsets (Macro F1)\n\n" + md(piv)
        piv2 = b.pivot_table(index=["model", "variant"], columns="subset", values="auroc").reset_index()
        piv2["model"] = piv2["model"].map(lambda m: DISPLAY.get(m, m))
        out += "\n### Broader MAGE subsets (AUROC)\n\n" + md(piv2)
        if (T / "mage_broader_by_generator.csv").exists():
            g = pd.read_csv(T / "mage_broader_by_generator.csv")
            frozen = g[g.variant == "frozen"]
            main = frozen[frozen.subset == "mage_main_test"].pivot_table(index="generator_family", columns="model", values="ai_recall").reset_index()
            out += "\n### MAGE main test: AI recall by generator family\n\n" + md(main)
            para = frozen[frozen.subset == "mage_ood_gpt4_paraphrased"]
            if len(para):
                para = para.pivot_table(index="generator_family", columns="model", values="ai_recall").reset_index()
                out += ("\n### Expanded paraphrase set: AI recall by source of the paraphrased text\n\n"
                        "MAGE labels every GPT-3.5 paraphrase as machine-generated, including paraphrases of human texts.\n\n" + md(para))
    else:
        out += "\n_Broader MAGE subsets not run yet (python -m src.data.prepare_mage_broader; python -m src.experiments.mage_broader)._\n"
    return out


def section_robustness() -> str:
    c = pd.read_csv(T / "content_robustness_summary.csv")
    f = pd.read_csv(T / "formatting_robustness_summary.csv").assign(transformation="spacing_normalized")
    r = pd.concat([c[["transformation", "model", "macro_f1_change"]], f[["transformation", "model", "macro_f1_change"]]])
    if (T / "distilbert_robustness_summary.csv").exists():
        r = pd.concat([r, pd.read_csv(T / "distilbert_robustness_summary.csv")[["transformation", "model", "macro_f1_change"]]])
    if (T / "capitalization_robustness.csv").exists():
        cap = pd.read_csv(T / "capitalization_robustness.csv")
        r = pd.concat([r, cap[["transformation", "model", "macro_f1_change"]]])
    r["Model"] = r.model.map(lambda m: DISPLAY[key(m)])
    piv = r.pivot_table(index="Model", columns="transformation", values="macro_f1_change").reset_index()
    return "## Test-time perturbations (Macro F1 change, frozen models)\n\n" + md(piv)


def section_per_domain() -> str:
    p = T / "hc3_per_domain_macro_f1.csv"
    return "## HC3 test Macro F1 by domain (in-domain models)\n\n" + md(pd.read_csv(p)) if p.exists() else ""


def section_heldout() -> str:
    p = T / "heldout_domain_summary.csv"
    if not p.exists():
        return "## Held-out-domain test\n\n_Not run yet (python -m src.experiments.heldout_domain)._\n"
    s = pd.read_csv(p)
    s["cell"] = s.apply(lambda r: f"{r.in_domain_ref_macro_f1:.3f} → {r.target_test_macro_f1:.3f}", axis=1)
    piv = s.pivot_table(index="held_out_domain", columns="model", values="cell", aggfunc="first").reset_index()
    mean = s.groupby("model").agg(mean_heldout_macro_f1=("target_test_macro_f1", "mean"), mean_change=("macro_f1_drop_vs_in_domain", "mean"),
                                  folds=("held_out_domain", "count")).reset_index()
    mean["model"] = mean["model"].map(lambda m: DISPLAY.get(m, m))
    return ("## Held-out-domain test (train on 4 HC3 domains, test on the 5th)\n\nIn-domain → held-out Macro F1 on the held-out domain's test split.\n\n"
            + md(piv) + "\n" + md(mean))


def section_augmentation() -> str:
    p = T / "augmentation_summary.csv"
    if not p.exists():
        return "## Augmentation training\n\n_Not run yet (python -m src.experiments.augmentation_training)._\n"
    s = pd.read_csv(p)
    out = "## Augmentation training (baseline → augmented Macro F1)\n\n"
    for run, g in s.groupby("run"):
        g = g.assign(cell=lambda d: d.macro_f1)
        piv = g.pivot_table(index=["model", "eval_set"], columns="variant", values="macro_f1").reset_index()
        piv["change"] = piv["augmented"] - piv["baseline"]
        piv["model"] = piv["model"].map(lambda m: DISPLAY.get(m, m))
        out += f"### Run `{run}`\n\n" + md(piv) + "\n"
    return out


def section_verification() -> str:
    p = T / "verification_report.csv"
    if not p.exists():
        return "## Verification\n\n_Run python -m src.evaluation.verify_results._\n"
    v = pd.read_csv(p)
    fails = v[v.status == "FAIL"]
    return f"## Verification\n\n{len(v) - len(fails)} of {len(v)} checks passed (results/tables/verification_report.csv).\n" + (md(fails) if len(fails) else "")


def section_promises() -> str:
    items = [
        ("Question-grouped, deduplicated HC3 splits", Path("results/tables/data_audit/hc3_cross_split_overlap_counts.csv")),
        ("Six compact models + DistilBERT", Path("results/distilbert/hc3_test/metrics.json")),
        ("Macro F1, per-class recall, AUROC, confusion matrices", Path("results/text_cnn/hc3_test/confusion_matrix.png")),
        ("Bootstrap confidence intervals", T / "bootstrap_confidence_intervals.csv"),
        ("ROC / precision-recall curves", Path("results/figures/hc3_roc_pr_curves.png")),
        ("Performance by domain", T / "hc3_per_domain_macro_f1.csv"),
        ("Held-out-domain testing (proposal exp. 02)", T / "heldout_domain_summary.csv"),
        ("Punctuation / spelling / formatting robustness", T / "content_robustness_summary.csv"),
        ("Capitalization robustness", T / "capitalization_robustness.csv"),
        ("DistilBERT robustness", T / "distilbert_robustness_summary.csv"),
        ("Augmentation training (proposal extension)", T / "augmentation_summary.csv"),
        ("HC3-to-MAGE transfer", T / "mage_transfer_summary.csv"),
        ("Broader MAGE subsets (check-in next step)", T / "mage_broader_summary.csv"),
        ("Computational cost (parameters, end-to-end time)", T / "end_to_end_efficiency.csv"),
        ("Qualitative error analysis", T / "error_analysis/representative_errors.csv"),
    ]
    rows = [{"Promised item": n, "Status": "done" if p.exists() else "NOT RUN", "Evidence": str(p)} for n, p in items]
    return "## Proposal / midpoint / check-in promises\n\n" + md(pd.DataFrame(rows))


def main() -> None:
    parts = [f"# AI-Generated Text Detection: final results summary\n\nGenerated {datetime.datetime.now():%Y-%m-%d %H:%M}. "
             "Label convention: 0 = human, 1 = AI. All thresholds chosen on HC3 validation (or source-domain validation for held-out-domain folds).\n",
             section_verification(), section_promises(), section_main(), section_per_domain(), section_heldout(), section_mage(),
             section_robustness(), section_augmentation(),
             "## Figures\n\n" + "".join(f"- `results/figures/{p.name}`\n" for p in sorted(Path("results/figures").glob("*.png")))]
    out = Path("results/FINAL_SUMMARY.md")
    out.write_text("\n".join(parts))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
