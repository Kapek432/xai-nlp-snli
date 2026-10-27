"""Offset-preserving native tokenization for the shared transformer adapter."""

from __future__ import annotations

import inspect
from collections import Counter
from typing import TYPE_CHECKING

import torch

from common.interface import Segment, TextBatch, TextInput
from common.perturbations import input_words
from common.tasks import get_dataset
from common.words import WordSpan
from neural.attribution import AttributionBatch

if TYPE_CHECKING:
    from transformers import BatchEncoding

    from neural.transformer import TransformerPredictProba

TokenKey = tuple[int | None, int, int, int]


def _token_counter(encoding: BatchEncoding, row: int) -> Counter[TokenKey]:
    ids = encoding["input_ids"][row]
    offsets = encoding["offset_mapping"][row]
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
        offsets = offsets.tolist()
    return Counter(
        (sequence, int(start), int(end), int(token_id))
        for sequence, (start, end), token_id in zip(
            encoding.sequence_ids(row), offsets, ids, strict=True
        )
    )


def _complete_words(
    canonical: list[WordSpan], full: Counter[TokenKey], retained: Counter[TokenKey]
) -> list[WordSpan]:
    result = []
    for word in canonical:
        sequence = 1 if word.segment == "hypothesis" else 0
        required = Counter(
            {
                key: count
                for key, count in full.items()
                if key[0] == sequence and key[1] < word.end and key[2] > word.start
            }
        )
        if required and not (required - retained):
            result.append(word)
    return result


def _content_words(item, encoding, row, special_tokens):
    # Use actual full native offsets, not a regex guessing at angle-bracket syntax.
    # OOV content mapped to UNK is retained unless the source is a literal marker.
    holes = []
    for sequence, (start, end) in zip(
        encoding.sequence_ids(row), encoding["offset_mapping"][row], strict=True
    ):
        if sequence is None or end <= start:
            continue
        original = item if isinstance(item, str) else item[sequence]
        if original[start:end] in special_tokens:
            segment = "text" if isinstance(item, str) else ("premise", "hypothesis")[sequence]
            holes.append((segment, start, end))
    result = []
    for word in input_words(item):
        cursor = word.start
        for segment, start, end in holes:
            if segment != word.segment or start >= word.end or end <= cursor:
                continue
            if start > cursor:
                result.append(
                    WordSpan(
                        word.text[cursor - word.start : start - word.start],
                        cursor,
                        start,
                        word.segment,
                    )
                )
            cursor = max(cursor, end)
        if cursor < word.end:
            result.append(
                WordSpan(word.text[cursor - word.start :], cursor, word.end, word.segment)
            )
    return result


def _input_columns(texts: TextBatch, pair: bool) -> tuple[list[str], list[str] | None]:
    if not texts:
        raise ValueError("Attribution batch cannot be empty")
    if pair:
        if any(
            not isinstance(t, tuple) or len(t) != 2 or not all(isinstance(s, str) for s in t)
            for t in texts
        ):
            raise ValueError("NLI models require premise/hypothesis pairs")
        left = [t[0] for t in texts]
        right = [t[1] for t in texts]
    else:
        if any(not isinstance(t, str) for t in texts):
            raise ValueError("Sentiment models require strings")
        left, right = list(texts), None
    return left, right


def _source_span(
    item: TextInput,
    sequence: int | None,
    start: int,
    end: int,
    canonical: list[WordSpan],
    special_tokens: list[str],
) -> WordSpan | None:
    pair = isinstance(item, tuple)
    if sequence not in {0, 1} or (not pair and sequence != 0):
        raise ValueError("Content token has no original input segment")
    segment: Segment = ("premise" if sequence == 0 else "hypothesis") if pair else "text"
    original = item[sequence] if pair else item
    if not 0 <= start <= end <= len(original):
        raise ValueError("Tokenizer offset is outside original text")
    text = original[start:end]
    if not text or text.isspace() or text in special_tokens:
        return None
    matches = [w for w in canonical if w.segment == segment and start < w.end and end > w.start]
    if not matches:
        raise ValueError("Tokenizer content span has no original word")
    start, end = max(start, matches[0].start), min(end, matches[-1].end)
    return WordSpan(original[start:end], start, end, segment)


def native_transformer_inputs(
    wrapper: TransformerPredictProba, texts: TextBatch
) -> dict[str, torch.Tensor]:
    """Tokenize native inputs without attribution alignment or untruncated second passes.

    Args:
        wrapper: Model and tokenizer whose native input contract is preserved.
        texts: Nonempty homogeneous batch matching the dataset.

    Returns:
        Supported model inputs on the wrapper device, suitable for training or prediction.
    """
    left, right = _input_columns(texts, get_dataset(wrapper.dataset_id).task_type == "nli")
    encoded = wrapper.tokenizer(
        left,
        text_pair=right,
        padding=True,
        truncation="longest_first",
        max_length=wrapper.max_len,
        return_tensors="pt",
    )
    accepted = inspect.signature(wrapper.model.forward).parameters
    return {name: value.to(wrapper.device) for name, value in encoded.items() if name in accepted}


def encode_transformer(wrapper: TransformerPredictProba, texts: TextBatch) -> AttributionBatch:
    """Keep native token IDs, masks, pair segments and Unicode offsets together.

    Args:
        wrapper: DistilBERT or BERT/HerBERT wrapper with a fast tokenizer.
        texts: Nonempty batch matching the dataset input type.

    Returns:
        Original token tensors and source spans. Structural tokens, literal special
        markers and whitespace-only tokens are held fixed during interpolation.

    Raises:
        ValueError: If input types or offsets are invalid or mapping is ambiguous.
    """
    pair = get_dataset(wrapper.dataset_id).task_type == "nli"
    left, right = _input_columns(texts, pair)
    encoded = wrapper.tokenizer(
        left,
        text_pair=right,
        padding=True,
        truncation="longest_first",
        max_length=wrapper.max_len,
        return_tensors="pt",
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
    )
    complete = wrapper.tokenizer(
        left,
        text_pair=right,
        padding=False,
        truncation=False,
        verbose=False,
        return_attention_mask=False,
        return_token_type_ids=False,
        return_offsets_mapping=True,
    )
    ids = encoded["input_ids"].to(wrapper.device)
    attention = encoded["attention_mask"].to(wrapper.device)
    special = encoded["special_tokens_mask"].bool().to(wrapper.device) | ~attention.bool()
    all_words, coverage, complete_words, source_prefix_ends = [], [], [], []
    source_words = []
    for row, item in enumerate(texts):
        sequence_ids = encoded.sequence_ids(row)
        ends = {"text": 0} if isinstance(item, str) else {"premise": 0, "hypothesis": 0}
        for sequence, (start, end) in zip(
            sequence_ids, encoded["offset_mapping"][row].tolist(), strict=True
        ):
            if sequence is not None and end > start:
                segment = "text" if isinstance(item, str) else ("premise", "hypothesis")[sequence]
                ends[segment] = max(ends[segment], end)
        source_prefix_ends.append(ends)
        canonical = _content_words(item, complete, row, wrapper.tokenizer.all_special_tokens)
        source_words.append(canonical)
        complete_words.append(
            _complete_words(canonical, _token_counter(complete, row), _token_counter(encoded, row))
        )
        token_words = []
        for column, (start, end) in enumerate(encoded["offset_mapping"][row].tolist()):
            if bool(special[row, column]):
                token_words.append(None)
                continue
            word = _source_span(
                item,
                sequence_ids[column],
                start,
                end,
                canonical,
                wrapper.tokenizer.all_special_tokens,
            )
            if word is None:
                special[row, column] = True
            token_words.append(word)
        all_words.append(token_words)
        total, retained = len(complete["input_ids"][row]), int(attention[row].sum())
        coverage.append(
            {"total_tokens": total, "retained_tokens": retained, "truncated": retained < total}
        )
    accepted = inspect.signature(wrapper.model.forward).parameters
    extras = {
        name: encoded[name].to(wrapper.device)
        for name in ("token_type_ids",)
        if name in encoded and name in accepted
    }
    # BERT and DistilBERT use absolute positions. Preserve them on the embedding path.
    if "position_ids" in accepted:
        extras["position_ids"] = torch.arange(ids.shape[1], device=wrapper.device).expand_as(ids)
    return AttributionBatch(
        ids,
        attention.sum(-1),
        attention,
        attention.bool(),
        special,
        all_words,
        coverage,
        extras,
        word_projection="overlap",
        complete_words=complete_words,
        source_prefix_ends=source_prefix_ends,
        source_words=source_words,
    )
