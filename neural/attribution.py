"""Tensor inputs and source-word metadata shared by neural attribution adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import torch
from torch import Tensor

from common.interface import PredictProbaModel, Segment, TextBatch, TextInput
from common.words import WordSpan, word_spans
from neural.encoding import pair_token_limits

if TYPE_CHECKING:
    from neural.bilstm import BiLSTMPredictProba


@dataclass
class AttributionBatch:
    """Encoded batch whose original masks remain fixed along an attribution path.

    Token arrays have shape (batch, sequence). token_words has the same layout,
    with None for structural tokens, padding and a synthetic empty-input UNK.
    Content OOV tokens retain their source spans. Offsets are Unicode code points
    relative to the owning source segment, never offsets into a joined NLI string.
    """

    input_ids: Tensor
    lengths: Tensor
    attention_mask: Tensor
    pooling_mask: Tensor
    special_mask: Tensor
    token_words: list[list[WordSpan | None]]
    coverage: list[dict[str, int | bool]]
    model_inputs: dict[str, Tensor] = field(default_factory=dict)
    word_projection: Literal["strict", "overlap"] = "strict"
    complete_words: list[list[WordSpan]] | None = None
    # Retained literal structural tokens can extend beyond the last content word.
    source_prefix_ends: list[dict[Segment, int]] | None = None
    # Canonical source occurrences split around literal native structural spans.
    # None keeps the legacy BiLSTM word boundaries.
    source_words: list[list[WordSpan]] | None = None


@runtime_checkable
class GradientModel(PredictProbaModel, Protocol):
    """Neural model adapter for differentiable, fixed-mask embedding explanations."""

    def encode_for_attribution(self, texts: TextBatch) -> AttributionBatch:
        """Encode original inputs and retain their structural metadata."""
        ...

    def attribution_embeddings(self, batch: AttributionBatch) -> tuple[Tensor, Tensor]:
        """Return original and reference embeddings with structural tokens fixed."""
        ...

    def attribution_logits(self, embedded: Tensor, batch: AttributionBatch) -> Tensor:
        """Return differentiable logits under the original masks and lengths."""
        ...


def _bilstm_words(
    wrapper: BiLSTMPredictProba, item: TextInput
) -> tuple[list[WordSpan | None], int]:
    if wrapper.mode in {"sst2", "text"}:
        if not isinstance(item, str):
            raise ValueError("Text model requires strings")
        words = word_spans(item)
        return list(words[: wrapper.max_len]), len(words)
    if isinstance(item, str):
        raise ValueError("NLI model requires premise/hypothesis pairs")
    premise = word_spans(item[0], segment="premise")
    hypothesis = word_spans(item[1], segment="hypothesis")
    p_count, h_count = pair_token_limits(
        len(premise), len(hypothesis), max_len=wrapper.max_len, version=wrapper.encoding_version
    )
    return [*premise[:p_count], None, *hypothesis[:h_count]], len(premise) + len(hypothesis) + 1


def bilstm_attribution_batch(wrapper: BiLSTMPredictProba, texts: TextBatch) -> AttributionBatch:
    """Pair the existing BiLSTM encoding with original word spans and immutable masks.

    Args:
        wrapper: Model wrapper whose checkpoint determines tokenization and truncation.
        texts: Nonempty batch of texts or NLI pairs matching the wrapper.

    Returns:
        Encoded IDs, fixed masks and retained source spans on the model device.

    Raises:
        ValueError: If the batch is empty, its input type is invalid or spans disagree with IDs.
    """
    if not texts:
        raise ValueError("Attribution batch cannot be empty")
    mapped = [_bilstm_words(wrapper, item) for item in texts]
    input_ids, lengths = wrapper._encode_batch(texts)
    token_words, coverage = [], []
    width = input_ids.shape[1]
    for row, (words, total) in enumerate(mapped):
        retained = len(words)
        if max(retained, 1) != int(lengths[row]):
            raise ValueError("Word mapping disagrees with checkpoint tokenization")
        token_words.append([*words, *([None] * (width - retained))])
        coverage.append(
            {
                "total_tokens": total,
                "retained_tokens": retained,
                "truncated": retained < total,
            }
        )
    input_ids = input_ids.to(wrapper.device)
    lengths = lengths.to(wrapper.device)
    attention = torch.arange(width, device=wrapper.device)[None, :] < lengths[:, None]
    special = torch.tensor(
        [[word is None for word in row] for row in token_words],
        dtype=torch.bool,
        device=wrapper.device,
    )
    return AttributionBatch(
        input_ids,
        lengths,
        attention,
        input_ids != wrapper.vocab.pad_id,
        special,
        token_words,
        coverage,
        model_inputs=(
            {"segment_ids": wrapper.model.segment_ids(input_ids, lengths)}
            if wrapper.model.architecture == "b"
            else {}
        ),
    )
