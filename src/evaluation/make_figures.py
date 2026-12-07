"""Generate every report figure from saved results into results/figures/.

Figures are skipped (with a message) when their input table does not exist yet.
Usage: python -m src.evaluation.make_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from src.experiments.detectors import DISPLAY, RESULT_DIR  # noqa: E402

OUT = Path("results/figures")
T = Path("results/tables")
ORDER = ["distilbert", "text_cnn", "tfidf_lr", "tfidf_mlp", "bilstm", "surface", "vanilla_rnn"]
COLORS = {"distilbert": "#176879", "text_cnn": "#2F6E9C", "tfidf_lr": "#579AB8", "tfidf_mlp": "#8FBBD3",
          "bilstm": "#D9703A", "surface": "#9A7B4F", "vanilla_rnn": "#B04A5A"}
plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12, "legend.fontsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
ALIAS = {"surface_only": "surface", "logistic_regression": "tfidf_lr"}


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print(f"saved {OUT / name}")


def name_of(m: str) -> str:
    return DISPLAY[ALIAS.get(m, m)]


def hc3_bars() -> None:
    ci = pd.read_csv(T / "bootstrap_confidence_intervals.csv")
    ci["key"] = ci.model.map(lambda m: ALIAS.get(m, m))
    ci = ci.set_index("key").loc[ORDER[::-1]]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh([DISPLAY[k] for k in ci.index], ci.macro_f1, color=[COLORS[k] for k in ci.index],
            xerr=[ci.macro_f1 - ci.ci_95_lower, ci.ci_95_upper - ci.macro_f1], capsize=4)
    for i, (v, hi) in enumerate(zip(ci.macro_f1, ci.ci_95_upper)):
        ax.text(hi + 0.002, i, f"{v:.4f}", va="center")
    ax.set_xlim(0.92, 1.01)
    ax.set_xlabel("Macro F1 on HC3 test (bars: question-grouped 95% bootstrap CI)")
    ax.set_title("HC3 held-out test: Macro F1")
    save(fig, "hc3_macro_f1_ci.png")


def roc_pr() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2))
    for m in ORDER:
        p = pd.read_parquet(f"results/{RESULT_DIR[m]}/hc3_test/predictions.parquet")
        fpr, tpr, _ = roc_curve(p.true_label, p.ai_probability)
        pr, rc, _ = precision_recall_curve(p.true_label, p.ai_probability)
        a.plot(np.maximum(fpr, 1e-5), tpr, label=DISPLAY[m], color=COLORS[m], lw=1.8)
        b.plot(rc, pr, label=DISPLAY[m], color=COLORS[m], lw=1.8)
    a.set_xscale("log"); a.set_xlim(1e-4, 1); a.set_ylim(0, 1.01)
    a.set_xlabel("False-positive rate (human flagged as AI, log scale)"); a.set_ylabel("True-positive rate (AI recall)")
    a.set_title("ROC curves, HC3 test")
    b.set_xlim(0.8, 1.0); b.set_ylim(0.6, 1.005)
    b.set_xlabel("Recall (AI)"); b.set_ylabel("Precision (AI)"); b.set_title("Precision-recall curves, HC3 test")
    b.legend(loc="lower left")
    save(fig, "hc3_roc_pr_curves.png")


def efficiency() -> None:
    e = pd.read_csv(T / "end_to_end_efficiency.csv")
    e["key"] = e.model.map(lambda m: ALIAS.get(m, {"surface_baseline": "surface"}.get(m, m)))
    f1 = {m: json.loads(Path(f"results/{RESULT_DIR[m]}/hc3_test/metrics.json").read_text())["macro_f1"] for m in ORDER}
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for _, r in e.iterrows():
        k = r.key
        ax.scatter(r.median_seconds, f1[k], s=60 + 300 * np.log10(r.parameter_count + 1) / 8, color=COLORS[k], alpha=0.9, edgecolor="white")
        offset = {"tfidf_lr": (-10, 10), "tfidf_mlp": (10, -22)}.get(k, (10, -4))
        ha = "right" if k == "tfidf_lr" else "left"
        ax.annotate(f"{DISPLAY[k]}\n{r.parameter_count / 1e6:.2f}M params" if r.parameter_count > 1e5 else f"{DISPLAY[k]}\n{int(r.parameter_count):,} params",
                    (r.median_seconds, f1[k]), textcoords="offset points", xytext=offset, fontsize=10, ha=ha)
    ax.set_xscale("log")
    ax.set_xlabel("Median end-to-end seconds for 11,903 HC3 texts (Apple MPS, log scale)")
    ax.set_ylabel("HC3 test Macro F1")
    ax.set_title("Accuracy versus inference cost")
    ax.set_xlim(0.12, 400)
    save(fig, "accuracy_efficiency.png")


def hc3_vs_mage() -> None:
    hc = {m: json.loads(Path(f"results/{RESULT_DIR[m]}/hc3_test/metrics.json").read_text())["macro_f1"] for m in ORDER}
    mg = pd.read_csv(T / "mage_transfer_summary.csv").assign(key=lambda d: d.model.map(lambda m: ALIAS.get(m, m))).set_index("key").macro_f1.to_dict()
    mg["distilbert"] = json.loads(Path("results/distilbert/mage_transfer/metrics.json").read_text())["macro_f1"]
    x = np.arange(len(ORDER)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(x - w / 2, [hc[m] for m in ORDER], w, label="HC3 test", color="#9CC3D8")
    ax.bar(x + w / 2, [mg[m] for m in ORDER], w, label="MAGE GPT-4 OOD (zero-shot)", color="#176879")
    for i, m in enumerate(ORDER):
        ax.text(i - w / 2, hc[m] + 0.01, f"{hc[m]:.3f}", ha="center", fontsize=9)
        ax.text(i + w / 2, mg[m] + 0.01, f"{mg[m]:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, [DISPLAY[m] for m in ORDER]); ax.set_ylim(0, 1.1); ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 1.22); ax.set_title("In-domain versus zero-shot transfer"); ax.legend(loc="upper center", ncol=2, frameon=False)
    save(fig, "hc3_vs_mage.png")


def robustness() -> None:
    c = pd.read_csv(T / "content_robustness_summary.csv")
    f = pd.read_csv(T / "formatting_robustness_summary.csv").assign(transformation="spacing_normalized")
    rows = pd.concat([c[["transformation", "model", "macro_f1_change"]], f[["transformation", "model", "macro_f1_change"]]])
    if (T / "distilbert_robustness_summary.csv").exists():
        rows = pd.concat([rows, pd.read_csv(T / "distilbert_robustness_summary.csv")[["transformation", "model", "macro_f1_change"]]])
    rows["key"] = rows.model.map(lambda m: ALIAS.get(m, m))
    piv = rows.pivot_table(index="key", columns="transformation", values="macro_f1_change").reindex([m for m in ORDER if m in set(rows.key)])
    cols = [("spacing_normalized", "Spacing normalization", "#9CC3D8"), ("punctuation_removed", "Punctuation removed", "#D9703A"),
            ("typo_swap_5pct", "5% adjacent-character swaps", "#176879")]
    x = np.arange(len(piv)); w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for j, (col, lab, colr) in enumerate(cols):
        vals = piv[col].fillna(0).to_numpy()
        ax.bar(x + (j - 1) * w, vals, w, label=lab, color=colr)
        for i, v in enumerate(vals):
            if abs(v) >= 0.01:
                ax.text(x[i] + (j - 1) * w, v - 0.012, f"{v:+.3f}", ha="center", fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, [DISPLAY[k] for k in piv.index]); ax.set_ylabel("Change in HC3 Macro F1")
    ax.set_title("Test-time perturbations (frozen models, no retraining)")
    ax.set_ylim(min(-0.3, float(np.nanmin(piv.to_numpy())) - 0.03), 0.02)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    save(fig, "robustness_deltas.png")


def heldout() -> None:
    p = T / "heldout_domain_summary.csv"
    if not p.exists():
        print("skip held-out figure: run src.experiments.heldout_domain"); return
    s = pd.read_csv(p)
    doms = ["reddit_eli5", "finance", "open_qa", "medicine", "wiki_csai"]
    models = [m for m in ["surface", "tfidf_lr", "tfidf_mlp", "text_cnn", "vanilla_rnn", "bilstm", "distilbert"] if m in set(s.model)]
    drop = s.pivot_table(index="model", columns="held_out_domain", values="macro_f1_drop_vs_in_domain").reindex(index=models, columns=doms)
    out = s.pivot_table(index="model", columns="held_out_domain", values="target_test_macro_f1").reindex(index=models, columns=doms)
    inn = s.pivot_table(index="model", columns="held_out_domain", values="in_domain_ref_macro_f1").reindex(index=models, columns=doms)
    fig, ax = plt.subplots(figsize=(13, 1.4 + 0.95 * len(models)))
    im = ax.imshow(drop.to_numpy(), cmap="OrRd_r", vmin=-0.3, vmax=0, aspect="auto")
    for i in range(len(models)):
        for j in range(len(doms)):
            if not np.isnan(out.iloc[i, j]):
                ax.text(j, i, f"{inn.iloc[i, j]:.3f} →\n{out.iloc[i, j]:.3f}", ha="center", va="center", fontsize=10,
                        color="white" if drop.iloc[i, j] < -0.18 else "black")
    ax.set_xticks(range(len(doms)), ["Reddit ELI5", "Finance", "Open QA", "Medicine", "Wiki CS/AI"])
    ax.set_yticks(range(len(models)), [DISPLAY[m] for m in models])
    ax.set_title("Held-out-domain test: in-domain → held-out Macro F1 (colour = change)")
    fig.colorbar(im, ax=ax, label="Macro F1 change", shrink=0.8)
    save(fig, "heldout_domain_heatmap.png")


def augmentation() -> None:
    p = T / "augmentation_summary.csv"
    if not p.exists():
        print("skip augmentation figure: run src.experiments.augmentation_training"); return
    s = pd.read_csv(p)
    s = s[s.run == "all_three"] if "all_three" in set(s.run) else s
    sets = [x for x in ["hc3_test_clean", "hc3_test_spacing_normalized", "hc3_test_punctuation_removed", "hc3_test_typo_swap_5pct",
                        "mage_ood_gpt4", "mage_ood_gpt4_paraphrased"] if x in set(s.eval_set)]
    labels = {"hc3_test_clean": "HC3 clean", "hc3_test_spacing_normalized": "Spacing", "hc3_test_punctuation_removed": "No punctuation",
              "hc3_test_typo_swap_5pct": "Typos", "mage_ood_gpt4": "MAGE GPT-4", "mage_ood_gpt4_paraphrased": "MAGE paraphrased"}
    models = list(dict.fromkeys(s.model))
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.6), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        d = s[s.model == m].pivot_table(index="eval_set", columns="variant", values="macro_f1").reindex(sets)
        x = np.arange(len(sets)); w = 0.38
        ax.bar(x - w / 2, d["baseline"], w, label="Original training", color="#9CC3D8")
        ax.bar(x + w / 2, d["augmented"], w, label="Augmented training", color="#176879")
        for i in range(len(sets)):
            ax.text(x[i] + w / 2, d["augmented"].iloc[i] + 0.01, f"{d['augmented'].iloc[i] - d['baseline'].iloc[i]:+.3f}", ha="center", fontsize=8)
        ax.set_xticks(x, [labels[v] for v in sets], rotation=30, ha="right"); ax.set_title(DISPLAY[m]); ax.set_ylim(0, 1.08)
    axes[0][0].set_ylabel("Macro F1"); axes[0][0].legend(loc="lower left")
    fig.suptitle("Augmentation training: original vs augmented model (labels = change)")
    save(fig, "augmentation_effect.png")


def mage_broader() -> None:
    p = T / "mage_broader_summary.csv"
    if not p.exists():
        print("skip broader-MAGE figure: run src.experiments.mage_broader"); return
    s = pd.read_csv(p)
    s = s[s.variant == "frozen"]
    subsets = [x for x in ["mage_ood_gpt4", "mage_ood_gpt4_paraphrased", "mage_main_test"] if x in set(s.subset)]
    labels = {"mage_ood_gpt4": "GPT-4 OOD", "mage_ood_gpt4_paraphrased": "GPT-4 OOD paraphrased", "mage_main_test": "Main test (10 domains, 27 LLMs)"}
    models = [m for m in ORDER if m in set(s.model)]
    x = np.arange(len(models)); w = 0.8 / len(subsets)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for j, sub in enumerate(subsets):
        d = s[s.subset == sub].set_index("model").reindex(models).macro_f1
        ax.bar(x + (j - (len(subsets) - 1) / 2) * w, d, w, label=labels[sub], color=["#9CC3D8", "#D9703A", "#176879"][j])
    ax.set_xticks(x, [DISPLAY[m] for m in models]); ax.set_ylim(0, 1); ax.set_ylabel("Macro F1 (frozen HC3 models)")
    ax.set_title("Zero-shot transfer to broader MAGE subsets"); ax.legend(loc="upper right")
    save(fig, "mage_broader.png")
    if (T / "mage_broader_by_domain.csv").exists():
        d = pd.read_csv(T / "mage_broader_by_domain.csv")
        d = d[(d.variant == "frozen") & (d.subset == "mage_main_test")]
        piv = d.pivot_table(index="model", columns="mage_domain", values="macro_f1").reindex([m for m in ORDER if m in set(d.model)])
        fig, ax = plt.subplots(figsize=(12, 1.2 + 0.7 * len(piv)))
        im = ax.imshow(piv.to_numpy(), cmap="Blues", vmin=0.3, vmax=1)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
        ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=30, ha="right"); ax.set_yticks(range(piv.shape[0]), [DISPLAY[m] for m in piv.index])
        ax.set_title("MAGE main test: Macro F1 by MAGE domain"); fig.colorbar(im, ax=ax, shrink=0.8)
        save(fig, "mage_main_test_by_domain.png")


def per_domain() -> None:
    p = T / "hc3_per_domain_metrics.csv"
    if not p.exists():
        print("skip per-domain figure: run src.evaluation.per_domain_metrics"); return
    d = pd.read_csv(p)
    doms = ["reddit_eli5", "finance", "open_qa", "medicine", "wiki_csai"]
    piv = d.pivot_table(index="model", columns="domain", values="macro_f1").reindex(index=ORDER, columns=doms)
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(piv.to_numpy(), cmap="Blues", vmin=0.75, vmax=1)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.iloc[i, j]:.3f}", ha="center", va="center", fontsize=10)
    ax.set_xticks(range(5), ["Reddit ELI5", "Finance", "Open QA", "Medicine", "Wiki CS/AI"]); ax.set_yticks(range(len(ORDER)), [DISPLAY[m] for m in ORDER])
    ax.set_title("HC3 test Macro F1 by domain (in-domain models)"); fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "hc3_per_domain_heatmap.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in [hc3_bars, roc_pr, efficiency, hc3_vs_mage, robustness, per_domain, heldout, augmentation, mage_broader]:
        try:
            fn()
        except Exception as error:  # noqa: BLE001
            print(f"figure {fn.__name__} failed: {error}")


if __name__ == "__main__":
    main()
