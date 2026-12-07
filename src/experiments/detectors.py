"""Shared detector utilities for the follow-up experiments.

* ``load_frozen(name)``: load any of the seven final checkpoints as a scorer.
* ``load_scorer_dir(kind, directory)``: load a scorer saved by ``train_detector``.
* ``train_detector(kind, train, validation)``: train a compact detector on any
  data frames with the main study's protocol: features or vocabulary fit on
  ``train`` only, epoch / hyperparameters and threshold chosen on ``validation``.

A scorer exposes ``predict(frame) -> np.ndarray`` (AI probabilities), the decision
``threshold``, ``save(directory)``, and ``info``.

Label convention everywhere: 0 = human-written, 1 = AI-generated.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.text_pipeline import Vocabulary, build_vocabulary, encode_texts
from src.evaluation.metrics import calculate_binary_metrics, select_threshold_by_macro_f1
from src.models.recurrent_classifier import RecurrentTextClassifier
from src.models.text_cnn import TextCNN
from src.models.tfidf_mlp import TfidfMLP

SEED = 42
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
COMPACT_MODELS = ["surface", "tfidf_lr", "tfidf_mlp", "text_cnn", "vanilla_rnn", "bilstm"]
ALL_MODELS = COMPACT_MODELS + ["distilbert"]
DISPLAY = {"surface": "Surface LR", "tfidf_lr": "TF-IDF LR", "tfidf_mlp": "TF-IDF MLP", "text_cnn": "TextCNN",
           "vanilla_rnn": "Vanilla RNN", "bilstm": "BiLSTM", "distilbert": "DistilBERT"}
# Folder names used by the main study for each model.
RESULT_DIR = {"surface": "surface_baseline", "tfidf_lr": "logistic_regression", "tfidf_mlp": "tfidf_mlp",
              "text_cnn": "text_cnn", "vanilla_rnn": "vanilla_rnn", "bilstm": "bilstm", "distilbert": "distilbert"}
CHECKPOINT_DIR = {k: Path("checkpoints") / v for k, v in RESULT_DIR.items()}


def get_device(preference: str = "auto") -> torch.device:
    """cuda > mps (Apple Silicon) > cpu, unless a device is forced."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = SEED) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def binary_metrics(y_true, probabilities, threshold) -> dict[str, float]:
    m = calculate_binary_metrics(np.asarray(y_true), np.asarray(probabilities, dtype=np.float64), float(threshold))
    keys = ["macro_f1", "auroc", "accuracy", "human_recall", "ai_recall"]
    out = {k: float(m[k]) for k in keys}
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    y = np.asarray(y_true)
    out["human_predicted_as_ai"] = int(((y == 0) & (pred == 1)).sum())
    out["ai_predicted_as_human"] = int(((y == 1) & (pred == 0)).sum())
    out["errors"] = out["human_predicted_as_ai"] + out["ai_predicted_as_human"]
    out["n"] = int(len(y))
    return out


@dataclass
class Scorer:
    kind: str
    threshold: float
    predict_fn: Callable[[pd.DataFrame], np.ndarray]
    save_fn: Callable[[Path], None] | None = None
    info: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.predict_fn(frame), dtype=np.float64)

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.save_fn is None:
            raise RuntimeError(f"{self.kind} scorer cannot be saved")
        self.save_fn(directory)
        (directory / "scorer_info.json").write_text(json.dumps(
            {"kind": self.kind, "threshold": self.threshold, "info": self.info}, indent=1, default=str))


# ------------------------------------------------------------------ low-level prediction helpers
def _tfidf(config_path: str) -> TfidfVectorizer:
    tc = yaml.safe_load(open(config_path))["tfidf"]
    return TfidfVectorizer(lowercase=bool(tc["lowercase"]), strip_accents=tc["strip_accents"], ngram_range=tuple(tc["ngram_range"]),
                           min_df=tc["min_df"], max_df=tc["max_df"], max_features=tc["max_features"],
                           sublinear_tf=bool(tc["sublinear_tf"]), dtype=np.float32)


def _mlp_probs(model, features, device, batch_size=256) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, features.shape[0], batch_size):
            x = torch.from_numpy(features[s:s + batch_size].toarray().astype(np.float32)).to(device)
            out.append(torch.sigmoid(model(x)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def _seq_probs(model, ids, lengths, device, batch_size=128) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(ids), batch_size):
            i = torch.from_numpy(ids[s:s + batch_size].astype(np.int64)).to(device)
            ln = torch.from_numpy(np.maximum(lengths[s:s + batch_size], 1).astype(np.int64)).to(device)
            out.append(torch.sigmoid(model(i, ln)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def _encoder(vocab: Vocabulary, max_length: int):
    def enc(frame: pd.DataFrame):
        ids, kept, _ = encode_texts(frame["text"].astype(str), vocab, max_length=max_length, lowercase=True)
        return ids, np.maximum(kept, 1)
    return enc


def _load_vocab(path: Path) -> Vocabulary:
    payload = json.loads(Path(path).read_text())
    return Vocabulary(tuple(str(t) for t in payload["tokens"]))


def _seq_model_from_checkpoint(kind: str, ck: dict) -> torch.nn.Module:
    if kind == "text_cnn":
        return TextCNN(vocabulary_size=int(ck["vocabulary_size"]), embedding_dim=int(ck["embedding_dim"]),
                       filter_count=int(ck["filter_count"]), kernel_sizes=list(ck["kernel_sizes"]), dropout=float(ck["dropout"]))
    return RecurrentTextClassifier(vocabulary_size=int(ck["vocabulary_size"]), embedding_dim=int(ck["embedding_dim"]),
                                   hidden_dim=int(ck["hidden_dim"]), cell_type=str(ck["cell_type"]),
                                   bidirectional=bool(ck["bidirectional"]), dropout=float(ck["dropout"]))


def distilbert_probabilities(model, tokenizer, texts, device, max_length=256, batch_size=32) -> np.ndarray:
    """Length-sorted dynamic padding; identical outputs to fixed padding up to float error."""
    texts = [str(t) for t in texts]
    order = np.argsort([len(t) for t in texts])
    probs = np.empty(len(texts))
    model.eval()
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            idx = order[s:s + batch_size]
            enc = tokenizer([texts[j] for j in idx], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            probs[idx] = torch.softmax(model(**enc).logits.float(), dim=1)[:, 1].cpu().numpy()
    return probs


# ------------------------------------------------------------------ loading saved scorers
def load_frozen(name: str, device: torch.device | None = None) -> Scorer:
    """Load one of the seven final models from ``checkpoints/``."""
    device = device or get_device()
    d = CHECKPOINT_DIR[name]
    if name == "surface":
        from src.training.train_surface_baseline import transform
        ck = joblib.load(d / "model.joblib")
        m = ck["model"]
        col = list(m.named_steps["classifier"].classes_).index(1)
        return Scorer(name, float(ck["threshold"]), lambda f: m.predict_proba(transform(f))[:, col], info={"source": str(d)})
    if name == "tfidf_lr":
        ck = joblib.load(d / "model.joblib")
        vec, clf = ck["vectorizer"], ck["classifier"]
        col = list(clf.classes_).index(1)
        return Scorer(name, float(ck["threshold"]), lambda f: clf.predict_proba(vec.transform(f["text"].astype(str)))[:, col], info={"source": str(d)})
    if name == "tfidf_mlp":
        vec = joblib.load(d / "vectorizer.joblib")
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        model = TfidfMLP(int(ck["input_dim"]), int(ck["hidden_dim"]), float(ck["dropout"]))
        model.load_state_dict(ck["model_state_dict"]); model.to(device)
        return Scorer(name, float(ck["threshold"]), lambda f: _mlp_probs(model, vec.transform(f["text"].astype(str)), device), info={"source": str(d)})
    if name in ("text_cnn", "vanilla_rnn", "bilstm"):
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        model = _seq_model_from_checkpoint(name, ck)
        model.load_state_dict(ck["model_state_dict"]); model.to(device)
        vocab = _load_vocab(Path("data/processed/sequences/vocabulary.json"))
        with np.load("data/processed/sequences/hc3_test_sequences.npz", allow_pickle=False) as z:
            max_length = int(z["input_ids"].shape[1])
        enc = _encoder(vocab, max_length)
        return Scorer(name, float(ck["threshold"]), lambda f: _seq_probs(model, *enc(f), device), info={"source": str(d), "max_length": max_length})
    if name == "distilbert":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        if not (d / "config.json").exists():
            raise FileNotFoundError(f"DistilBERT checkpoint missing: place the fine-tuned model files in {d}/")
        meta = json.loads((d / "training_metadata.json").read_text())
        tok = AutoTokenizer.from_pretrained(d, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(d, local_files_only=True).to(device)
        ml = int(meta["config"]["maximum_length"])
        return Scorer(name, float(meta["threshold"]), lambda f: distilbert_probabilities(model, tok, f["text"], device, ml), info={"source": str(d)})
    raise ValueError(f"Unknown model: {name}")


def load_scorer_dir(kind: str, directory: Path, device: torch.device | None = None) -> Scorer:
    """Load a scorer written by ``Scorer.save`` (held-out-domain and augmentation runs)."""
    device = device or get_device()
    d = Path(directory)
    if kind == "surface":
        from src.training.train_surface_baseline import transform
        ck = joblib.load(d / "model.joblib"); m = ck["model"]
        return Scorer(kind, float(ck["threshold"]), lambda f: m.predict_proba(transform(f))[:, 1], info=ck.get("config", {}))
    if kind == "tfidf_lr":
        ck = joblib.load(d / "model.joblib"); vec, clf = ck["vectorizer"], ck["classifier"]
        return Scorer(kind, float(ck["threshold"]), lambda f: clf.predict_proba(vec.transform(f["text"].astype(str)))[:, 1], info=ck.get("config", {}))
    if kind == "tfidf_mlp":
        vec = joblib.load(d / "vectorizer.joblib")
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        model = TfidfMLP(int(ck["input_dim"]), int(ck["hidden_dim"]), float(ck["dropout"]))
        model.load_state_dict(ck["model_state_dict"]); model.to(device)
        return Scorer(kind, float(ck["threshold"]), lambda f: _mlp_probs(model, vec.transform(f["text"].astype(str)), device), info=ck.get("config", {}))
    if kind in ("text_cnn", "vanilla_rnn", "bilstm"):
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        model = _seq_model_from_checkpoint(kind, ck)
        model.load_state_dict(ck["model_state_dict"]); model.to(device)
        enc = _encoder(_load_vocab(d / "vocabulary.json"), int(ck["max_length"]))
        return Scorer(kind, float(ck["threshold"]), lambda f: _seq_probs(model, *enc(f), device), info=ck.get("config", {}))
    raise ValueError(f"Unknown kind: {kind}")


# ------------------------------------------------------------------ training
def _select_lr(make, xtr, ytr, xva, yva, grid):
    best, rows = None, []
    for c, cw in grid:
        m = make(c, cw).fit(xtr, ytr)
        pv = m.predict_proba(xva)[:, 1]
        t, f1 = select_threshold_by_macro_f1(yva, pv, THRESHOLD_GRID)
        auc = binary_metrics(yva, pv, t)["auroc"]
        rows.append({"C": c, "class_weight": str(cw), "threshold": t, "validation_macro_f1": f1, "validation_auroc": auc})
        rank = (f1, auc, -abs(t - 0.5), -c)
        if best is None or rank > best[0]:
            best = (rank, m, t, {"C": c, "class_weight": str(cw), "validation_macro_f1": f1})
    return best[1], best[2], best[3], rows


def _train_surface(tr, va, device, **_):
    from src.training.train_surface_baseline import transform
    grid = [(c, cw) for c in [0.01, 0.1, 1.0, 10.0, 100.0] for cw in [None, "balanced"]]
    make = lambda c, cw: Pipeline([("scaler", StandardScaler()), ("classifier", LogisticRegression(
        C=c, class_weight=cw, solver="liblinear", max_iter=2000, random_state=SEED))])
    m, t, cfg, rows = _select_lr(make, transform(tr), tr.label.to_numpy(), transform(va), va.label.to_numpy(), grid)
    save = lambda d: joblib.dump({"model": m, "threshold": t, "config": cfg}, d / "model.joblib")
    return Scorer("surface", t, lambda f: m.predict_proba(transform(f))[:, 1], save, cfg, rows)


def _train_tfidf_lr(tr, va, device, **_):
    cfg = yaml.safe_load(open("configs/logistic_regression.yaml"))
    vec = _tfidf("configs/logistic_regression.yaml")
    xtr = vec.fit_transform(tr.text.astype(str)); xva = vec.transform(va.text.astype(str))
    grid = [(float(c), cw) for c in cfg["model"]["c_values"] for cw in cfg["model"]["class_weights"]]
    make = lambda c, cw: LogisticRegression(C=c, class_weight=cw, solver="liblinear", max_iter=1000, random_state=SEED)
    m, t, info, rows = _select_lr(make, xtr, tr.label.to_numpy(), xva, va.label.to_numpy(), grid)
    info["tfidf_features"] = len(vec.vocabulary_)
    save = lambda d: joblib.dump({"vectorizer": vec, "classifier": m, "threshold": t, "config": info}, d / "model.joblib")
    return Scorer("tfidf_lr", t, lambda f: m.predict_proba(vec.transform(f["text"].astype(str)))[:, 1], save, info, rows)


def _train_tfidf_mlp(tr, va, device, max_epochs=None, **_):
    from src.training.train_tfidf_mlp import train_one_configuration
    cfg = yaml.safe_load(open("configs/tfidf_mlp.yaml"))
    training = dict(cfg["training"])
    if max_epochs:
        training["max_epochs"] = int(max_epochs)
    vec = _tfidf("configs/tfidf_mlp.yaml")
    xtr = vec.fit_transform(tr.text.astype(str)); xva = vec.transform(va.text.astype(str))
    exp = next(e for e in cfg["experiments"] if e["name"] == "hidden256")  # configuration selected in the main study
    r = train_one_configuration(experiment=exp, train_features=xtr, train_labels=tr.label.to_numpy(), validation_features=xva,
                                validation_labels=va.label.to_numpy(), training_config=training, thresholds=THRESHOLD_GRID,
                                seed=SEED, device=device)
    model = r["model"]
    info = {"experiment": exp["name"], "best_epoch": r["best_epoch"], "training_seconds": r["training_seconds"], "tfidf_features": len(vec.vocabulary_)}

    def save(d):
        joblib.dump(vec, d / "vectorizer.joblib")
        torch.save({"model_state_dict": r["state_dict"], "input_dim": xtr.shape[1], "hidden_dim": int(exp["hidden_dim"]),
                    "dropout": float(exp["dropout"]), "threshold": r["threshold"], "config": info}, d / "model.pt")
    return Scorer("tfidf_mlp", float(r["threshold"]), lambda f: _mlp_probs(model, vec.transform(f["text"].astype(str)), device), save, info, r["history"])


def _sequence_inputs(tr):
    tcfg = yaml.safe_load(open("configs/token_sequences.yaml"))["tokenization"]
    vocab, _ = build_vocabulary(tr.text.astype(str), max_size=int(tcfg["vocabulary_size"]),
                                min_frequency=int(tcfg["minimum_frequency"]), lowercase=bool(tcfg["lowercase"]))
    _, _, lens = encode_texts(tr.text.astype(str), vocab, max_length=1, lowercase=True)
    L = int(math.ceil(np.percentile(lens, float(tcfg["length_percentile"]))))
    L = max(int(tcfg["minimum_sequence_length"]), min(L, int(tcfg["maximum_sequence_length"])))
    return vocab, L


def _train_sequence(kind, tr, va, device, max_epochs=None, **_):
    vocab, L = _sequence_inputs(tr)
    enc = _encoder(vocab, L)

    def data(f):
        ids, lengths = enc(f)
        return {"input_ids": ids, "lengths": lengths, "labels": f.label.to_numpy()}
    if kind == "text_cnn":
        from src.training.train_text_cnn import train_experiment
        cfg = yaml.safe_load(open("configs/text_cnn.yaml"))
        exp = next(e for e in cfg["experiments"] if e["name"] == "filters128")
        training = dict(cfg["training"])
        if max_epochs:
            training["max_epochs"] = int(max_epochs)
        r = train_experiment(experiment=exp, vocabulary_size=len(vocab), model_config=cfg["model"], training_config=training,
                             train_data=data(tr), validation_data=data(va), thresholds=THRESHOLD_GRID, seed=SEED, device=device)
        arch = {"vocabulary_size": len(vocab), "embedding_dim": int(cfg["model"]["embedding_dim"]), "filter_count": int(exp["filter_count"]),
                "kernel_sizes": list(cfg["model"]["kernel_sizes"]), "dropout": float(exp["dropout"])}
    else:
        from src.training.train_recurrent import train_one
        cfg = yaml.safe_load(open(f"configs/{kind}.yaml"))
        exp = cfg["experiments"][0] if kind == "bilstm" else next(e for e in cfg["experiments"] if e["name"] == "hidden128")
        training = dict(cfg["training"])
        if max_epochs:
            training["max_epochs"] = int(max_epochs)
        r = train_one(experiment=exp, vocabulary_size=len(vocab), model_cfg=cfg["model"], training_cfg=training,
                      train_data=data(tr), validation_data=data(va), threshold_values=THRESHOLD_GRID, seed=SEED, device=device)
        arch = {"vocabulary_size": len(vocab), "embedding_dim": int(cfg["model"]["embedding_dim"]), "hidden_dim": int(exp["hidden_dim"]),
                "cell_type": str(cfg["model"]["cell_type"]), "bidirectional": bool(cfg["model"]["bidirectional"]), "dropout": float(exp["dropout"])}
    model = r["model"]
    info = {"experiment": exp["name"], "best_epoch": r["best_epoch"], "training_seconds": r["training_seconds"],
            "vocabulary_size": len(vocab), "max_length": L}

    def save(d):
        (d / "vocabulary.json").write_text(json.dumps({"tokens": list(vocab.tokens), "pad_id": vocab.pad_id, "unk_id": vocab.unk_id}))
        torch.save({**arch, "model_state_dict": r["state_dict"], "threshold": r["threshold"], "max_length": L, "config": info}, d / "model.pt")
    return Scorer(kind, float(r["threshold"]), lambda f: _seq_probs(model, *enc(f), device), save, info, r["history"])


def train_detector(kind: str, train: pd.DataFrame, validation: pd.DataFrame, device: torch.device | None = None,
                   max_epochs: int | None = None) -> Scorer:
    """Train ``kind`` on ``train``; select epoch / hyperparameters and threshold on ``validation``.

    Neural models use the configuration selected in the main study (TF-IDF MLP hidden 256,
    TextCNN 128 filters, vanilla RNN hidden 128, BiLSTM hidden 64). ``max_epochs`` is only
    for quick checks; leave it ``None`` to use each config's maximum.
    """
    device = device or get_device()
    set_seed(SEED)
    start = time.time()
    if kind == "surface":
        s = _train_surface(train, validation, device)
    elif kind == "tfidf_lr":
        s = _train_tfidf_lr(train, validation, device)
    elif kind == "tfidf_mlp":
        s = _train_tfidf_mlp(train, validation, device, max_epochs=max_epochs)
    elif kind in ("text_cnn", "vanilla_rnn", "bilstm"):
        s = _train_sequence(kind, train, validation, device, max_epochs=max_epochs)
    else:
        raise ValueError(f"train_detector does not support {kind}; DistilBERT uses src.training.train_distilbert*")
    s.info["wall_seconds"] = time.time() - start
    s.info["device"] = str(device)
    return s


def load_hc3() -> dict[str, pd.DataFrame]:
    return {s: pd.read_parquet(f"data/processed/hc3_{s}.parquet") for s in ["train", "validation", "test"]}
