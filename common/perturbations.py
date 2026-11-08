"""Shared occurrence selection and perturbation for explainers and faithfulness."""

from __future__ import annotations

import math
from typing import Literal

from common.interface import Segment, TextInput
from common.words import WordSpan, word_spans

Removal = Literal["delete", "mask"]
Ranking = Literal["signed", "absolute"]


def input_words(item: TextInput) -> list[WordSpan]:
    """Return original occurrences, premise first for a pair.

    Args:
        item: A text or a premise/hypothesis pair.

    Returns:
        Words and isolated punctuation with Unicode offsets and segment ownership.
    """
    if isinstance(item, str):
        return word_spans(item)
    return [
        *word_spans(item[0], segment="premise"),
        *word_spans(item[1], segment="hypothesis"),
    ]


def top_k_indices(
    importances: list[float], k_percent: float, *, ranking: Ranking = "signed"
) -> list[int]:
    """Rank occurrences stably and select ceil(k%); a positive k retains at least one.

    Args:
        importances: Finite scores for visible word occurrences only.
        k_percent: Percentage from 0 through 100; zero selects nothing.
        ranking: Descending signed importance or descending absolute importance.

    Returns:
        Selected indices in ranking order, breaking ties by original occurrence order.

    Raises:
        ValueError: If a score, percentage or ranking is invalid.
    """
    if not math.isfinite(k_percent) or not 0 <= k_percent <= 100:
        raise ValueError("k_percent must be finite and within [0, 100]")
    if ranking not in {"signed", "absolute"} or not all(map(math.isfinite, importances)):
        raise ValueError("Invalid ranking or nonfinite importance")
    count = math.ceil(len(importances) * k_percent / 100)

    def key(index: int) -> float:
        return abs(importances[index]) if ranking == "absolute" else importances[index]

    return sorted(range(len(importances)), key=key, reverse=True)[:count]


def perturb_input(
    item: TextInput,
    selected: list[int],
    *,
    removal: Removal = "delete",
    mask_token: str | None = None,
    keep_only: bool = False,
    words: list[WordSpan] | None = None,
    visible_ends: dict[Segment, int] | None = None,
) -> TextInput:
    """Replace selected occurrences or their complement in the visible source text.

    Args:
        item: Original text or premise/hypothesis pair.
        selected: Unique occurrence indices into words (or all original occurrences).
        removal: Delete occurrences or replace each by the explicit model-specific mask.
        mask_token: Required nonblank marker for masking; no universal mask is assumed.
        keep_only: Remove the complement, as used for sufficiency.
        words: Optional model-visible occurrences, including clipped partial words.
            When supplied, each segment ends at its last visible occurrence so deleting
            words cannot expose an originally truncated suffix.
        visible_ends: Optional source cutoffs including retained literal structural tokens.
            Requires words; each endpoint must contain every visible word in its segment.

    Returns:
        Perturbed input of the same shape, preserving whitespace within the visible prefix.

    Raises:
        ValueError: If indices, spans, removal strategy or mask are invalid.
    """
    if removal not in {"delete", "mask"}:
        raise ValueError(f"Unknown removal: {removal}")
    if removal == "mask" and (not isinstance(mask_token, str) or not mask_token.strip()):
        raise ValueError("An explicit nonblank mask token is required")
    visible_only = words is not None
    occurrences = input_words(item) if words is None else words
    if any(type(index) is not int or not 0 <= index < len(occurrences) for index in selected):
        raise ValueError("Occurrence index out of range or not an integer")
    if len(set(selected)) != len(selected):
        raise ValueError("Occurrence indices must be unique")
    texts: dict[Segment, str] = (
        {"text": item} if isinstance(item, str) else {"premise": item[0], "hypothesis": item[1]}
    )
    if visible_ends is not None and (
        words is None
        or set(visible_ends) != set(texts)
        or any(
            type(end) is not int or not 0 <= end <= len(texts[segment])
            for segment, end in visible_ends.items()
        )
    ):
        raise ValueError("Visible endpoints must match the source segments and require words")
    last_end: dict[Segment, int] = {}
    for word in occurrences:
        text = texts.get(word.segment)
        if text is None or not 0 <= word.start < word.end <= len(text):
            raise ValueError("Word span lies outside its input segment")
        if word.start < last_end.get(word.segment, 0) or text[word.start : word.end] != word.text:
            raise ValueError("Word spans must be ordered, nonoverlapping and match source text")
        last_end[word.segment] = word.end
    if visible_ends is not None and any(
        visible_ends[segment] < end for segment, end in last_end.items()
    ):
        raise ValueError("Visible endpoints must include every visible word")
    selected_set = set(selected)
    for segment, text in texts.items():
        end = (
            visible_ends[segment]
            if visible_ends is not None
            else last_end.get(segment, 0)
            if visible_only
            else len(text)
        )
        pieces = []
        cursor = 0
        for index, word in enumerate(occurrences):
            if word.segment != segment:
                continue
            remove = index not in selected_set if keep_only else index in selected_set
            if remove:
                pieces.extend([text[cursor : word.start], mask_token if removal == "mask" else ""])
                cursor = word.end
        pieces.append(text[cursor:end])
        texts[segment] = "".join(pieces)
    return texts["text"] if isinstance(item, str) else (texts["premise"], texts["hypothesis"])
