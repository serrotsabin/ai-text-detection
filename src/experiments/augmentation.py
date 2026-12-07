"""Text transformations shared by the robustness and augmentation experiments.

Test-time perturbations (``perturb_test``) reuse the exact functions and seed of the
robustness study. Training augmentation (``augment_frame``) uses the same transformation
types but a different typo seed, so augmented training text never equals a perturbed
test text produced by the robustness study.
"""
from __future__ import annotations

import hashlib

import pandas as pd

from src.evaluation.evaluate_formatting_robustness import normalize_formatting
from src.evaluation.text_perturbations import inject_adjacent_swap_typos, remove_punctuation

TEST_TYPO_SEED = 42      # seed used by the robustness study (test-time)
TRAIN_TYPO_SEED = 2027   # seed used for training augmentation
VALIDATION_TYPO_SEED = 2028
AUGMENTATIONS = ("spacing", "punctuation", "typo")


def transform(text: str, kind: str, sample_id: str, seed: int) -> str:
    if kind == "spacing":
        return normalize_formatting(text)
    if kind == "punctuation":
        return remove_punctuation(text)
    if kind == "typo":
        return inject_adjacent_swap_typos(text, sample_id=sample_id, seed=seed, word_fraction=0.05)
    if kind == "lowercase":
        return str(text).lower()
    if kind == "uppercase":
        return str(text).upper()
    raise ValueError(f"Unknown transformation: {kind}")


def _pick(sample_id: str, kinds: tuple[str, ...], salt: str) -> str:
    digest = hashlib.sha256(f"{salt}:{sample_id}".encode()).digest()
    return kinds[int.from_bytes(digest[:4], "big") % len(kinds)]


def augment_frame(frame: pd.DataFrame, kinds=AUGMENTATIONS, seed: int = TRAIN_TYPO_SEED, salt: str = "train") -> pd.DataFrame:
    """Return original rows + one augmented copy per row.

    Each copy gets one transformation, chosen deterministically from ``kinds`` by a hash of
    its sample_id; labels, question_id and domain are unchanged, so question grouping
    (and therefore leakage control) is preserved. If a transformation leaves a text
    unchanged, the copy is dropped to avoid exact duplicates.
    """
    kinds = tuple(kinds)
    rows = frame.copy()
    rows["augmentation"] = "none"
    aug = frame.copy()
    aug["augmentation"] = [_pick(s, kinds, salt) for s in aug["sample_id"]]
    aug["text"] = [transform(t, k, s, seed) for t, k, s in zip(aug["text"].astype(str), aug["augmentation"], aug["sample_id"])]
    aug["sample_id"] = aug["sample_id"].astype(str) + "__aug_" + aug["augmentation"]
    aug = aug[aug["text"] != frame["text"].astype(str).to_numpy()]
    return pd.concat([rows, aug], ignore_index=True)


def perturb_test(frame: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Test-time perturbation identical to the robustness study (typo seed 42)."""
    out = frame.copy()
    out["text"] = [transform(t, kind, s, TEST_TYPO_SEED) for t, s in zip(out["text"].astype(str), out["sample_id"])]
    return out
