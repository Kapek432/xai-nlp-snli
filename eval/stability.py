"""Stability of explanations under input or stochastic perturbations."""

from __future__ import annotations

import logging

from common.interface import Explanation

logger = logging.getLogger(__name__)


def rank_stability(
    explanations: list[Explanation],
) -> float:
    """Average pairwise rank correlation across repeated explanations.

    Raises:
        NotImplementedError: Optional add-on; implemented in Sprint 5 if chosen.
    """
    del explanations
    logger.debug("rank_stability skeleton called")
    raise NotImplementedError("Stability metrics are an optional Sprint 5 add-on")
