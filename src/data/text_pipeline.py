"""Deterministic vocabulary and token-sequence utilities."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def tokenize(text: str, lowercase: bool = True) -> list[str]:
    """Tokenize words/numbers and retain individual punctuation symbols."""
    if lowercase:
        text = text.lower()
    return TOKEN_PATTERN.findall(text)


@dataclass(frozen=True)
class Vocabulary:
    tokens: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.tokens) < 2:
            raise ValueError("Vocabulary must contain PAD and UNK tokens.")
        if self.tokens[0] != PAD_TOKEN or self.tokens[1] != UNK_TOKEN:
            raise ValueError("Vocabulary indices 0 and 1 must be PAD and UNK.")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Vocabulary tokens must be unique.")

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return 1

    def __len__(self) -> int:
        return len(self.tokens)

    def token_to_id(self) -> dict[str, int]:
        return {token: index for index, token in enumerate(self.tokens)}


def build_vocabulary(
    texts: Iterable[str],
    *,
    max_size: int,
    min_frequency: int,
    lowercase: bool = True,
) -> tuple[Vocabulary, Counter[str]]:
    """Build a deterministic vocabulary from training texts only."""
    if max_size < 2:
        raise ValueError("max_size must be at least 2.")
    if min_frequency < 1:
        raise ValueError("min_frequency must be at least 1.")

    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize(str(text), lowercase=lowercase))

    candidates = [
        (token, frequency)
        for token, frequency in counts.items()
        if frequency >= min_frequency and token not in {PAD_TOKEN, UNK_TOKEN}
    ]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    selected = [token for token, _ in candidates[: max_size - 2]]
    return Vocabulary(tuple([PAD_TOKEN, UNK_TOKEN, *selected])), counts


def encode_texts(
    texts: Iterable[str],
    vocabulary: Vocabulary,
    *,
    max_length: int,
    lowercase: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode and pad texts.

    Returns:
        input_ids, retained_lengths, original_token_lengths
    """
    if max_length <= 0:
        raise ValueError("max_length must be positive.")

    text_list = [str(text) for text in texts]
    token_to_id = vocabulary.token_to_id()
    input_ids = np.full(
        (len(text_list), max_length),
        vocabulary.pad_id,
        dtype=np.int32,
    )
    retained_lengths = np.zeros(len(text_list), dtype=np.int32)
    original_lengths = np.zeros(len(text_list), dtype=np.int32)

    for row_index, text in enumerate(text_list):
        tokens = tokenize(text, lowercase=lowercase)
        original_lengths[row_index] = len(tokens)
        retained = tokens[:max_length]
        retained_lengths[row_index] = len(retained)
        if retained:
            input_ids[row_index, : len(retained)] = [
                token_to_id.get(token, vocabulary.unk_id) for token in retained
            ]

    return input_ids, retained_lengths, original_lengths
