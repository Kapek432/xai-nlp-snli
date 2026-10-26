"""Agreement helpers (rank correlation, top-k overlap)."""

from __future__ import annotations

import logging

from common.interface import Explanation

logger = logging.getLogger(__name__)


def rank_correlation(
    explanation_a: Explanation,
    explanation_b: Explanation,
) -> float:
    """Compute Spearman correlation between aligned explanation ranks.

    Args:
        explanation_a: First explanation in the shared word order.
        explanation_b: Second explanation aligned to the same words.

    Returns:
        Spearman rank correlation between the explanations.

    Raises:
        NotImplementedError: This function is a placeholder for a later project stage.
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
    """Compute Jaccard overlap of the top-k absolute-importance words.

    Args:
        explanation_a: First word-level explanation.
        explanation_b: Aligned word-level explanation to compare.
        k: Number of highest-importance words to include.

    Returns:
        Jaccard overlap of the selected word sets.

    Raises:
        NotImplementedError: This function is a placeholder for a later project stage.
    """
    del explanation_a, explanation_b, k
    logger.debug("top_k_overlap skeleton called")
    raise NotImplementedError("Agreement metrics will be implemented in later sprints")
