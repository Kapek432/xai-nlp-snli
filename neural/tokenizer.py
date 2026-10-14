"""Lightweight whitespace tokenizer for BiLSTM baselines."""

from __future__ import annotations

import re

_PUNCT_SPLIT = re.compile(r"([.!?,;:\"()\[\]{}])")
_WHITESPACE = re.compile(r"\s+")


def tokenize(text: str) -> list[str]:
    """Lower-case text and split on whitespace / isolated punctuation.

    Args:
        text: Raw sentence or document fragment.

    Returns:
        List of tokens (may be empty for blank input).
    """
    lowered = text.strip().lower()
    if not lowered:
        return []
    spaced = _PUNCT_SPLIT.sub(r" \1 ", lowered)
    return [tok for tok in _WHITESPACE.split(spaced) if tok]
