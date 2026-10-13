"""Agreement helpers (rank correlation, top-k overlap)."""

from __future__ import annotations

import logging

from common.interface import Explanation

logger = logging.getLogger(__name__)


def rank_correlation(
    explanation_a: Explanation,
    explanation_b: Explanation,
) -> float:
    """Spearman rank correlation between two aligned explanations.

    Raises:
        NotImplementedError: Full logic lands in later sprints.
    """
    del explanation_a, explanation_b
    logger.debug("rank_correlation skeleton called")
    raise NotImplementedError("Agreement metrics will be implemented in later sprints")


def top_k_overlap(
    explanation_a: Explanation,
    explanation_b: Explanation,
    *,
    k: int,
) -> float:
    """Jaccard overlap of the top-k absolute-importance words.

    Raises:
        NotImplementedError: Full logic lands in later sprints.
    """
    del explanation_a, explanation_b, k
    logger.debug("top_k_overlap skeleton called")
    raise NotImplementedError("Agreement metrics will be implemented in later sprints")
