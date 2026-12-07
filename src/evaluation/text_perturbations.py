"""Deterministic text perturbations for test-time robustness experiments."""
from __future__ import annotations

import hashlib
import random
import re
import string


WORD_PATTERN = re.compile(r"[A-Za-z]{5,}")
PUNCTUATION_TO_SPACE = str.maketrans({character: " " for character in string.punctuation})


def remove_punctuation(text: str) -> str:
    """Replace ASCII punctuation with spaces and normalize whitespace."""
    without_punctuation = str(text).translate(PUNCTUATION_TO_SPACE)
    return " ".join(without_punctuation.split())


def _sample_seed(sample_id: str, seed: int) -> int:
    """Derive a stable per-sample seed independent of Python hash randomization."""
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def inject_adjacent_swap_typos(
    text: str,
    *,
    sample_id: str,
    seed: int = 42,
    word_fraction: float = 0.05,
) -> str:
    """Swap internal adjacent letters in a fixed fraction of eligible words.

    Eligible words contain at least five ASCII letters. Selection and swap
    locations are deterministic for each sample ID and seed. At least one word
    is changed when an input contains an eligible word and word_fraction > 0.
    """
    if not 0.0 <= word_fraction <= 1.0:
        raise ValueError("word_fraction must be between 0 and 1.")

    original = str(text)
    matches = list(WORD_PATTERN.finditer(original))
    if not matches or word_fraction == 0.0:
        return original

    change_count = max(1, round(len(matches) * word_fraction))
    change_count = min(change_count, len(matches))
    rng = random.Random(_sample_seed(str(sample_id), seed))
    selected = set(rng.sample(range(len(matches)), change_count))

    pieces: list[str] = []
    cursor = 0
    for index, match in enumerate(matches):
        pieces.append(original[cursor : match.start()])
        word = match.group(0)
        if index in selected:
            characters = list(word)
            # Keep the first and final letters fixed. For five-letter words,
            # valid left positions are 1 and 2.
            valid_left_positions = [
                left
                for left in range(1, len(characters) - 2)
                if characters[left] != characters[left + 1]
            ]
            if valid_left_positions:
                left = rng.choice(valid_left_positions)
                characters[left], characters[left + 1] = (
                    characters[left + 1],
                    characters[left],
                )
                word = "".join(characters)
        pieces.append(word)
        cursor = match.end()
    pieces.append(original[cursor:])
    return "".join(pieces)
