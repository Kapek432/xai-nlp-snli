"""Faithfulness metrics (comprehensiveness and sufficiency)."""

from __future__ import annotations

import logging
from typing import Literal

from common.interface import Explanation, PredictProbaModel, TextBatch

logger = logging.getLogger(__name__)

RemovalStrategy = Literal["delete", "mask"]


def comprehensiveness(
    model: PredictProbaModel,
    texts: TextBatch,
    explanations: list[Explanation],
    *,
    k_percents: list[float],
    removal: RemovalStrategy = "delete",
) -> list[dict[str, float]]:
    """Measure drop in predicted-class probability after removing top-k words.

    Args:
        model: Model with ``predict_proba``.
        texts: Original inputs aligned with ``explanations``.
        explanations: Word-level explanations to evaluate.
        k_percents: List of k values as percentages of tokens (e.g. 1, 5, 10).
        removal: How important words are removed (``delete`` or ``mask``).

    Returns:
        Per-example dicts mapping ``k`` labels to comprehensiveness scores.

    Raises:
        NotImplementedError: Full logic lands in Sprint 3.
    """
    del model, texts, explanations, k_percents, removal
    logger.debug("comprehensiveness skeleton called")
    raise NotImplementedError("Faithfulness metrics will be implemented in Sprint 3")


def sufficiency(
    model: PredictProbaModel,
    texts: TextBatch,
    explanations: list[Explanation],
    *,
    k_percents: list[float],
    removal: RemovalStrategy = "delete",
) -> list[dict[str, float]]:
    """Measure drop when keeping only top-k words from an explanation.

    Args:
        model: Model with ``predict_proba``.
        texts: Original inputs aligned with ``explanations``.
        explanations: Word-level explanations to evaluate.
        k_percents: List of k values as percentages of tokens.
        removal: How non-selected words are handled (``delete`` or ``mask``).

    Returns:
        Per-example dicts mapping ``k`` labels to sufficiency scores.

    Raises:
        NotImplementedError: Full logic lands in Sprint 3.
    """
    del model, texts, explanations, k_percents, removal
    logger.debug("sufficiency skeleton called")
    raise NotImplementedError("Faithfulness metrics will be implemented in Sprint 3")
