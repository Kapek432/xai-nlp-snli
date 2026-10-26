"""Aggregate subword token attributions to word-level scores."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

from common.interface import Segment, TokenAttribution

Aggregation = Literal["sum", "mean", "max"]

# Match the existing BiLSTM punctuation boundaries without losing original case or offsets.
_WORD_PATTERN = re.compile(r'[.!?,;:"()\[\]{}]|[^\s.!?,;:"()\[\]{}]+')


@dataclass(frozen=True)
class WordSpan:
    """One occurrence in an original segment, using half-open Unicode offsets."""

    text: str
    start: int
    end: int
    segment: Segment = "text"


def word_spans(text: str, *, segment: Segment = "text") -> list[WordSpan]:
    """Split original text using the shared word and punctuation boundaries.

    Args:
        text: Original, unnormalized input text.
        segment: Text or NLI segment owning these offsets.

    Returns:
        Occurrences in source order; isolated punctuation also counts as an occurrence.
    """
    return [WordSpan(m.group(), m.start(), m.end(), segment) for m in _WORD_PATTERN.finditer(text)]


def aggregate_token_scores(
    words: list[WordSpan],
    scores: list[float],
    *,
    offsets: list[tuple[int, int]],
    segments: list[Segment | None],
    special_mask: list[bool],
    aggregation: Aggregation = "sum",
    projection: Literal["strict", "overlap"] = "strict",
    complete_words: list[WordSpan] | None = None,
) -> list[TokenAttribution]:
    """Aggregate by original spans, independently of WordPiece or BPE token spelling.

    Args:
        words: Original word occurrences in source order.
        scores: Scalar token attributions before display normalization.
        offsets: Token spans relative to their own original segment.
        segments: Segment for each token; special tokens may have None.
        special_mask: Explicit structural-token flags; content UNK is not special.
        aggregation: Sum, mean, or signed score with largest absolute magnitude.
        projection: Strict one-word mapping or proportional character-overlap projection
            when normalization causes one model token to span several source words.
        complete_words: Words whose full native tokenization survived truncation; retain
            their original spans even if normalization dropped combining marks.

    Returns:
        Seen words only, clipped to retained token spans if truncation cuts a word.

    Raises:
        ValueError: If arrays disagree, scores are nonfinite or a token has ambiguous mapping.
    """
    if aggregation not in {"sum", "mean", "max"}:
        raise ValueError(f"Unknown aggregation: {aggregation}")
    if projection not in {"strict", "overlap"}:
        raise ValueError("Unknown word projection")
    if not len(scores) == len(offsets) == len(segments) == len(special_mask):
        raise ValueError("Token arrays must have equal lengths")
    grouped: dict[int, list[tuple[float, int, int]]] = {}
    for score, (start, end), segment, special in zip(
        scores, offsets, segments, special_mask, strict=True
    ):
        if not math.isfinite(score):
            raise ValueError("Token importance must be finite")
        if special:
            continue
        if start < 0 or end <= start:
            raise ValueError("Invalid content token offset")
        matches = [
            i
            for i, word in enumerate(words)
            if word.segment == segment and start < word.end and end > word.start
        ]
        if not matches or (len(matches) != 1 and projection == "strict"):
            raise ValueError("Content token must map to exactly one word in its segment")
        overlap = {
            index: min(end, words[index].end) - max(start, words[index].start) for index in matches
        }
        denominator = sum(overlap.values())
        for index in matches:
            word = words[index]
            portion = score * overlap[index] / denominator
            grouped.setdefault(index, []).append(
                (portion, max(start, word.start), min(end, word.end))
            )
    result = []
    complete = {(w.segment, w.start, w.end) for w in (complete_words or [])}
    for index, word in enumerate(words):
        if index not in grouped:
            continue
        values = grouped[index]
        scores_for_word = [item[0] for item in values]
        importance = sum(scores_for_word)
        if aggregation == "mean":
            importance /= len(values)
        elif aggregation == "max":
            importance = max(scores_for_word, key=abs)
        start = min(item[1] for item in values)
        end = max(item[2] for item in values)
        if (word.segment, word.start, word.end) in complete:
            start, end = word.start, word.end
        result.append(
            TokenAttribution(
                word=word.text[start - word.start : end - word.start],
                importance=float(importance),
                segment=word.segment,
                start=start,
                end=end,
            )
        )
    return result


SPECIAL_TOKENS: frozenset[str] = frozenset(
    {
        "[CLS]",
        "[SEP]",
        "[PAD]",
        "[UNK]",
        "[MASK]",
        "<s>",
        "</s>",
        "<pad>",
        "<unk>",
        "<mask>",
    }
)


def _is_wordpiece_continuation(token: str) -> bool:
    return token.startswith("##")


def _normalize_wordpiece(token: str) -> str:
    return token[2:] if token.startswith("##") else token


def _is_special(token: str) -> bool:
    return token in SPECIAL_TOKENS


def aggregate_subwords_to_words(
    tokens: list[str],
    importances: list[float],
    *,
    aggregation: Aggregation = "sum",
    exclude_special: bool = True,
    segments: list[Segment | None] | None = None,
    offsets: list[tuple[int, int]] | None = None,
) -> list[TokenAttribution]:
    """Merge WordPiece (or similar) token scores into word-level attributions.

    Continuation pieces are recognized by the ``##`` prefix used by BERT/DistilBERT
    WordPiece tokenizers. Special tokens can be dropped or kept as singleton words.

    Args:
        tokens: Tokenizer output tokens aligned with ``importances``.
        importances: Per-token importance scores.
        aggregation: How to combine pieces of one word (``sum``, ``mean``, ``max``).
        exclude_special: If True, drop tokens in ``SPECIAL_TOKENS``.
        segments: Optional per-token segment labels (premise / hypothesis / text).
        offsets: Half-open character spans in each original segment, in Unicode code points.

    Returns:
        Word-level attributions in left-to-right order.

    Raises:
        ValueError: If input lengths differ or aggregation is unknown.
    """
    if len(tokens) != len(importances):
        raise ValueError(
            f"tokens and importances length mismatch: {len(tokens)} != {len(importances)}"
        )
    if segments is not None and len(segments) != len(tokens):
        raise ValueError(f"segments length mismatch: {len(segments)} != {len(tokens)}")
    if offsets is not None and len(offsets) != len(tokens):
        raise ValueError("offsets length mismatch")

    words: list[TokenAttribution] = []
    current_pieces: list[str] = []
    current_scores: list[float] = []
    current_segment: Segment | None = None
    current_offsets: list[tuple[int, int]] = []

    def flush() -> None:
        nonlocal current_pieces, current_scores, current_segment, current_offsets
        if not current_pieces:
            return
        word = "".join(current_pieces)
        if aggregation == "sum":
            score = float(sum(current_scores))
        elif aggregation == "mean":
            score = float(sum(current_scores) / len(current_scores))
        elif aggregation == "max":
            score = float(max(current_scores, key=abs))
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")
        words.append(
            TokenAttribution(
                word=word,
                importance=score,
                segment=current_segment,
                start=current_offsets[0][0] if current_offsets else None,
                end=current_offsets[-1][1] if current_offsets else None,
            )
        )
        current_pieces = []
        current_scores = []
        current_segment = None
        current_offsets = []

    for index, token in enumerate(tokens):
        score = float(importances[index])
        segment = segments[index] if segments is not None else None

        if _is_special(token):
            flush()
            if not exclude_special:
                words.append(TokenAttribution(word=token, importance=score, segment=segment))
            continue

        if _is_wordpiece_continuation(token):
            if current_pieces and segment != current_segment:
                flush()
            if not current_pieces:
                # Orphan continuation: treat as its own word surface.
                current_pieces = [_normalize_wordpiece(token)]
                current_scores = [score]
                current_segment = segment
            else:
                current_pieces.append(_normalize_wordpiece(token))
                current_scores.append(score)
            if offsets is not None:
                current_offsets.append(offsets[index])
            continue

        flush()
        current_pieces = [_normalize_wordpiece(token)]
        current_scores = [score]
        current_segment = segment
        if offsets is not None:
            current_offsets = [offsets[index]]

    flush()
    return words
