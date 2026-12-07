"""Download and prepare broader MAGE test sets (Li et al., ACL 2024; https://huggingface.co/datasets/yaful/MAGE).

Subsets
-------
* ``ood_gpt_para``  test_ood_set_gpt_para.csv — the GPT-4 unseen-domain set with machine texts
                     paraphrased by gpt-3.5-turbo (a paraphrase attack).
* ``main_test``      test.csv — the cross-domain / cross-model test split (about 60k texts,
                     10 domains, 27 generators), with a ``src`` column naming domain and generator.
* ``ood_gpt``        test_ood_set_gpt.csv — the set already used in the main study (re-downloaded
                     only to confirm it matches data/raw/mage_test_ood_gpt.csv).

Preparation (same rules as prepare_mage_ood_gpt.py)
-------------------------------------------------
* MAGE labels are 1 = human, 0 = machine; they are inverted to the project convention
  0 = human, 1 = AI (original kept in ``mage_original_label``).
* Empty texts and exact duplicate texts are removed; texts that appear with both labels are dropped.
* Texts that exactly match any HC3 text are removed (MAGE contains an ELI5 domain).
* ``src`` is parsed into ``mage_domain`` and ``generator`` / ``generator_family`` for breakdowns.

Usage
-----
python -m src.data.prepare_mage_broader                # download (needs internet) + prepare
python -m src.data.prepare_mage_broader --no-download  # prepare files already in data/raw/mage/
If the download fails, download the CSVs manually from
https://huggingface.co/datasets/yaful/MAGE/tree/main into data/raw/mage/ and rerun with --no-download.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw/mage")
OUT_DIR = Path("data/processed")
AUDIT_PATH = Path("results/tables/mage_broader_data_audit.csv")
FILES = {"ood_gpt": "test_ood_set_gpt.csv", "ood_gpt_para": "test_ood_set_gpt_para.csv", "main_test": "test.csv"}
OUTPUTS = {"ood_gpt": "mage_ood_gpt_recheck.parquet", "ood_gpt_para": "mage_ood_gpt_para.parquet", "main_test": "mage_main_test.parquet"}
DOMAINS = ["cmv", "yelp", "xsum", "tldr", "eli5", "wp", "roct", "hswag", "squad", "sci_gen"]
FAMILIES = [("gpt-3.5-trubo", "OpenAI GPT-3.5"), ("gpt-3.5-turbo", "OpenAI GPT-3.5"), ("text-davinci-003", "OpenAI GPT-3"),
            ("text-davinci-002", "OpenAI GPT-3"), ("gpt_neox", "EleutherAI"), ("gpt_j", "EleutherAI"), ("glm130b", "GLM"),
            ("flan_t5", "FLAN-T5"), ("opt_iml", "OPT"), ("opt_", "OPT"), ("bloom", "BigScience"), ("t0_", "BigScience"),
            ("_7b", "LLaMA"), ("_13b", "LLaMA"), ("_30b", "LLaMA"), ("_65b", "LLaMA")]


def download(names: list[str]) -> None:
    from huggingface_hub import hf_hub_download
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = RAW_DIR / FILES[name]
        if target.exists():
            print(f"present: {target}")
            continue
        print(f"downloading {FILES[name]} from yaful/MAGE ...", flush=True)
        path = hf_hub_download(repo_id="yaful/MAGE", filename=FILES[name], repo_type="dataset")
        shutil.copy(path, target)
        print(f"saved: {target}")


def parse_src(src: str) -> tuple[str, str, str]:
    s = str(src).lower()
    domain = next((d for d in sorted(DOMAINS, key=len, reverse=True) if s.startswith(d + "_") or s == d), "unknown")
    if "human" in s:
        return domain, "human", "Human"
    rest = s[len(domain) + 1:] if domain != "unknown" else s
    family = next((fam for key, fam in FAMILIES if key in rest), "Other")
    return domain, rest, family


def prepare(name: str, hc3_texts: set[str]) -> dict:
    raw = pd.read_csv(RAW_DIR / FILES[name])
    raw.columns = [c.strip().lower() for c in raw.columns]
    if not {"text", "label"} <= set(raw.columns):
        raise ValueError(f"{FILES[name]} must contain text and label columns; found {list(raw.columns)}")
    audit = {"subset": name, "raw_rows": len(raw)}
    data = raw[["text", "label"] + (["src"] if "src" in raw.columns else [])].copy()
    data = data[data["text"].notna() & data["text"].astype(str).str.strip().ne("")]
    data["text"] = data["text"].astype(str)
    data["label"] = data["label"].astype(int)
    if set(data["label"].unique()) - {0, 1}:
        raise ValueError(f"unexpected labels in {FILES[name]}")
    audit["after_empty_removed"] = len(data)
    conflicting = data.groupby("text")["label"].nunique()
    conflicting = set(conflicting[conflicting > 1].index)
    data = data[~data["text"].isin(conflicting)]
    audit["conflicting_label_texts_removed"] = len(conflicting)
    before = len(data)
    data = data.drop_duplicates("text")
    audit["exact_duplicates_removed"] = before - len(data)
    before = len(data)
    data = data[~data["text"].isin(hc3_texts)]
    audit["hc3_overlap_removed"] = before - len(data)
    data = data.reset_index(drop=True)
    out = pd.DataFrame({"sample_id": [f"mage_{name}_{i:06d}" for i in range(len(data))], "text": data["text"],
                        "label": 1 - data["label"], "mage_original_label": data["label"]})
    if "src" in data:
        parsed = [parse_src(s) for s in data["src"]]
        out["src"] = data["src"].astype(str)
        out["mage_domain"] = [p[0] for p in parsed]
        out["generator"] = [p[1] for p in parsed]
        out["generator_family"] = [p[2] for p in parsed]
        bad = out[(out.generator == "human") != (out.label == 0)]
        audit["src_label_mismatch"] = len(bad)
        print(f"{name}: most common src values:", data["src"].astype(str).value_counts().head(5).to_dict())
        if name != "main_test":
            human_bad = int(((out.label == 0) & (out.generator != "human")).sum())
            if human_bad > 0.01 * len(out):
                raise ValueError(f"{human_bad} human-labelled rows have a machine src; check the label convention.")
            out.loc[out.label == 1, ["generator", "generator_family"]] = ["gpt4", "GPT-4"]
            if name == "ood_gpt_para":
                # MAGE labels every GPT-3.5 paraphrase as machine text, including paraphrases of human texts
                # (src ending in "_human_para"); keep the two sources apart so recall is not mixed.
                human_src = (out.label == 1) & out["src"].str.endswith("_human_para")
                out.loc[(out.label == 1) & ~human_src, ["generator", "generator_family"]] = ["gpt4_para", "GPT-4 paraphrased by GPT-3.5"]
                out.loc[human_src, ["generator", "generator_family"]] = ["human_para", "Human text paraphrased by GPT-3.5"]
            out.loc[out.label == 0, ["generator", "generator_family"]] = ["human", "Human"]
        elif len(bad) > 0.01 * len(out):
            raise ValueError(f"{len(bad)} rows have a src (human/machine) that disagrees with the label after inversion; "
                             "check the label convention of this MAGE file before continuing.")
    out["label_name"] = out["label"].map({0: "human", 1: "ai"})
    out["dataset"] = "MAGE"
    out["evaluation_set"] = name
    assert np.array_equal(out["label"].to_numpy(), 1 - out["mage_original_label"].to_numpy())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_DIR / OUTPUTS[name], index=False)
    audit.update({"final_rows": len(out), "human": int((out.label == 0).sum()), "ai": int((out.label == 1).sum()),
                  "output": str(OUT_DIR / OUTPUTS[name])})
    print(audit)
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--subsets", nargs="+", default=list(FILES), choices=list(FILES))
    args = ap.parse_args()
    if not args.no_download:
        try:
            download(args.subsets)
        except Exception as error:  # noqa: BLE001
            print(f"\nDownload failed: {error}\nDownload the CSV files manually from https://huggingface.co/datasets/yaful/MAGE/tree/main "
                  f"into {RAW_DIR}/ and rerun with --no-download.")
            raise SystemExit(1)
    hc3 = pd.read_parquet("data/processed/hc3_deduplicated.parquet")
    hc3_texts = set(hc3["text"].astype(str))
    audits = [prepare(n, hc3_texts) for n in args.subsets if (RAW_DIR / FILES[n]).exists()]
    if "ood_gpt" in args.subsets and (OUT_DIR / OUTPUTS["ood_gpt"]).exists():
        a = pd.read_parquet(OUT_DIR / OUTPUTS["ood_gpt"]); b = pd.read_parquet("data/processed/mage_ood_gpt_test.parquet")
        same = set(a.text) == set(b.text) and len(a) == len(b)
        print(f"Re-downloaded GPT-4 OOD set identical to the main-study file: {same}")
        for x in audits:
            if x["subset"] == "ood_gpt":
                x["identical_to_main_study_file"] = same
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audits).to_csv(AUDIT_PATH, index=False)
    print(f"Saved audit: {AUDIT_PATH}")


if __name__ == "__main__":
    main()
