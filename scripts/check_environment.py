"""Check that this machine can run the project. Run from the project root:

    python scripts/check_environment.py

Prints OK / WARN / FAIL for Python, packages, the compute device, data files,
checkpoints and disk space. Exit code 1 only for FAIL items.
"""
from __future__ import annotations

import importlib
import platform
import shutil
import sys
from pathlib import Path

status = {"FAIL": 0}


def report(level: str, msg: str) -> None:
    status[level] = status.get(level, 0) + 1
    print(f"[{level:4s}] {msg}")


def main() -> None:
    root = Path.cwd()
    if not (root / "src").is_dir() or not (root / "configs").is_dir():
        report("FAIL", f"run this from the project root (the folder that contains src/ and configs/); current: {root}")
        sys.exit(1)
    v = sys.version_info
    report("OK" if (3, 11) <= (v.major, v.minor) < (3, 14) else "FAIL", f"Python {platform.python_version()} (needs 3.11, 3.12 or 3.13; 3.11 recommended)")
    report("OK", f"Platform {platform.system()} {platform.machine()} {platform.mac_ver()[0] or ''}".strip())
    for pkg in ["numpy", "pandas", "pyarrow", "sklearn", "scipy", "torch", "transformers", "tokenizers", "safetensors",
                "huggingface_hub", "yaml", "joblib", "matplotlib"]:
        try:
            mod = importlib.import_module(pkg)
            report("OK", f"{pkg} {getattr(mod, '__version__', '')}")
        except Exception as error:  # noqa: BLE001
            report("FAIL", f"{pkg} not importable ({error}); run: python -m pip install -r requirements.txt")
    try:
        import torch
        if torch.backends.mps.is_available():
            report("OK", "Apple GPU (MPS) available: neural models will use it")
        elif torch.cuda.is_available():
            report("OK", f"CUDA GPU available: {torch.cuda.get_device_name(0)}")
        else:
            report("WARN", "no GPU backend; everything runs on CPU (TextCNN folds ~30 min each, DistilBERT steps much slower)")
    except Exception:  # noqa: BLE001
        pass
    required = ["data/processed/hc3_train.parquet", "data/processed/hc3_validation.parquet", "data/processed/hc3_test.parquet",
                "data/processed/hc3_deduplicated.parquet", "data/processed/hc3_split_manifest.csv", "data/processed/mage_ood_gpt_test.parquet",
                "data/processed/sequences/vocabulary.json", "data/processed/sequences/hc3_test_sequences.npz"]
    for f in required:
        report("OK" if (root / f).exists() else "FAIL", f"data: {f}")
    for d in ["surface_baseline/model.joblib", "logistic_regression/model.joblib", "tfidf_mlp/model.pt", "tfidf_mlp/vectorizer.joblib",
              "text_cnn/model.pt", "vanilla_rnn/model.pt", "bilstm/model.pt"]:
        report("OK" if (root / "checkpoints" / d).exists() else "FAIL", f"checkpoint: checkpoints/{d}")
    db = root / "checkpoints/distilbert"
    have_db = all((db / f).exists() for f in ["config.json", "model.safetensors", "tokenizer.json", "training_metadata.json"])
    report("OK" if have_db else "WARN", "DistilBERT checkpoint in checkpoints/distilbert/" + ("" if have_db else
           " is missing: copy config.json, model.safetensors, tokenizer.json, tokenizer_config.json, training_metadata.json there "
           "(DistilBERT steps are skipped without it)"))
    free = shutil.disk_usage(root).free / 1e9
    report("OK" if free > 5 else "WARN", f"free disk space {free:.1f} GB (about 3 GB needed with MAGE data)")
    print(f"\n{status.get('OK', 0)} OK, {status.get('WARN', 0)} warnings, {status['FAIL']} failures")
    sys.exit(1 if status["FAIL"] else 0)


if __name__ == "__main__":
    main()
