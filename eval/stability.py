"""Stability of explanations under input or stochastic perturbations."""

from __future__ import annotations

import logging

from common.interface import Explanation

logger = logging.getLogger(__name__)


def rank_stability(
    explanations: list[Explanation],
) -> float:
    """Compute average pairwise rank correlation across explanation repeats.

    Args:
        explanations: Aligned explanations from repeated runs or perturbations.

    Returns:
        Mean pairwise correlation of explanation ranks.

    Raises:
        NotImplementedError: This function is a placeholder for a later project stage.
    """
    del explanations
    logger.debug("rank_stability skeleton called")
    raise NotImplementedError("Stability metrics are an optional Sprint 5 add-on")
