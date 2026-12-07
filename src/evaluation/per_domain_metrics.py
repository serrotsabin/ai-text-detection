"""Per-domain HC3 test metrics for all seven models (proposal: "performance by domain").

Uses the saved frozen-model test predictions; no retraining.
Usage: python -m src.evaluation.per_domain_metrics
Outputs: results/tables/hc3_per_domain_macro_f1.csv (wide) and hc3_per_domain_metrics.csv (long).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.experiments.detectors import DISPLAY, RESULT_DIR, binary_metrics


def main() -> None:
    rows = []
    for model, folder in RESULT_DIR.items():
        path = Path(f"results/{folder}/hc3_test/predictions.parquet")
        if not path.exists():
            print(f"skip {model}: {path} missing")
            continue
        pred = pd.read_parquet(path)
        thr = json.loads(Path(f"results/{folder}/hc3_test/metrics.json").read_text())["threshold"]
        for domain, g in pred.groupby("domain"):
            rows.append({"model": model, "display": DISPLAY[model], "domain": domain, **binary_metrics(g.true_label, g.ai_probability, thr)})
    long = pd.DataFrame(rows)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    long.to_csv("results/tables/hc3_per_domain_metrics.csv", index=False)
    wide = long.pivot_table(index="display", columns="domain", values="macro_f1").reset_index().rename(columns={"display": "model"})
    wide.to_csv("results/tables/hc3_per_domain_macro_f1.csv", index=False)
    print(wide.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
