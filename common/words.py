"""Aggregate subword token attributions to word-level scores."""

from __future__ import annotations

from typing import Literal

from common.interface import Segment, TokenAttribution

Aggregation = Literal["sum", "mean", "max"]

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
