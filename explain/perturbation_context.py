"""Shared source occurrences and fixed original targets for perturbation methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.interface import PredictProbaModel, Segment, TextBatch, TextInput
from common.perturbations import input_words
from common.words import WordSpan, aggregate_token_scores


def validate_inputs(texts: TextBatch, target: int | None) -> None:
    """Validate homogeneous native inputs and a nonnegative class index.

    Args:
        texts: Strings or pairs of strings.
        target: Optional fixed target.

    Raises:
        ValueError: If inputs or target violate the shared interface.
    """
    if target is not None and (type(target) is not int or target < 0):
        raise ValueError("Target must be a nonnegative class index")
    if not isinstance(texts, list):
        raise ValueError("Inputs must be a list")
    pairs = [isinstance(item, tuple) for item in texts]
    if any(pairs) and not all(pairs):
        raise ValueError("Input batch must be homogeneous")
    for item in texts:
        if not isinstance(item, str) and not (
            isinstance(item, tuple) and len(item) == 2 and all(isinstance(s, str) for s in item)
        ):
            raise ValueError("Each input must be text or a premise/hypothesis pair")


def probabilities(
    model: PredictProbaModel, texts: TextBatch, *, classes: int | None = None
) -> np.ndarray:
    """Read finite normalized class probabilities with a stable class dimension.

    Args:
        model: Probability model.
        texts: Nonempty batch to score.
        classes: Required class count when checking perturbations.

    Returns:
        A two-dimensional floating array.

    Raises:
        ValueError: If shape, values or normalization violate the probability contract.
    """
    result = np.asarray(model.predict_proba(texts), dtype=float)
    if (
        result.ndim != 2
        or result.shape[0] != len(texts)
        or result.shape[1] < 2
        or (classes is not None and result.shape[1] != classes)
        or not np.isfinite(result).all()
        or (result < 0).any()
        or (result > 1).any()
        or not np.allclose(result.sum(axis=1), 1.0, atol=1e-5, rtol=0)
    ):
        raise ValueError("predict_proba must return finite normalized class probabilities")
    return result


@dataclass
class PerturbationContext:
    """Visible words plus the prediction and target on the original unmodified input."""

    words: list[WordSpan]
    predicted: int | None
    target: int | None
    original_probabilities: np.ndarray | None
    coverage: dict[str, object]
    visible_ends: dict[Segment, int]


def prepare_context(
    model: PredictProbaModel | None, item: TextInput, target: int | None
) -> PerturbationContext:
    """Use the same visible-word projection as IG, retaining original input prediction.

    Args:
        model: Optional model; text-only random uses every original occurrence.
        item: One validated input.
        target: Explicit class or original argmax.

    Returns:
        Context shared by random and leave-one-out perturbation explanations.

    Raises:
        ValueError: If target cannot be resolved against the model schema.
    """
    words = input_words(item)
    full_ends = (
        {"text": len(item)}
        if isinstance(item, str)
        else {"premise": len(item[0]), "hypothesis": len(item[1])}
    )
    visible_ends = dict(full_ends)
    coverage = {"total_words": len(words), "retained_words": len(words), "truncated": False}
    encode = getattr(model, "encode_for_attribution", None)
    if callable(encode):
        batch = encode([item])
        token_words = batch.token_words[0]
        projected = aggregate_token_scores(
            batch.source_words[0] if batch.source_words is not None else words,
            [0.0] * len(token_words),
            offsets=[(w.start, w.end) if w is not None else (0, 0) for w in token_words],
            segments=[w.segment if w is not None else None for w in token_words],
            special_mask=batch.special_mask[0].tolist(),
            aggregation="sum",
            projection=batch.word_projection,
            complete_words=batch.complete_words[0] if batch.complete_words is not None else None,
        )
        words = [WordSpan(a.word, a.start, a.end, a.segment) for a in projected]
        coverage = dict(batch.coverage[0])
        if coverage["truncated"]:
            visible_ends = {segment: 0 for segment in full_ends}
            if batch.source_prefix_ends is not None:
                visible_ends.update(batch.source_prefix_ends[0])
            for word in words:
                visible_ends[word.segment] = max(visible_ends[word.segment], word.end)
    if model is None:
        if target is not None:
            raise ValueError("A target class requires a model")
        return PerturbationContext(words, None, None, None, coverage, visible_ends)
    original = probabilities(model, [item])[0]
    predicted = int(original.argmax())
    target = predicted if target is None else target
    if target >= len(original):
        raise ValueError("Target class index is outside the model label schema")
    return PerturbationContext(words, predicted, target, original, coverage, visible_ends)
