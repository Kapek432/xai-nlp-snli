"""Hypothesis-artifact analysis for NLI explanations."""

from __future__ import annotations

import logging

from common.interface import Explanation

logger = logging.getLogger(__name__)


def hypothesis_mass(explanation: Explanation) -> float:
    """Fraction of absolute importance assigned to hypothesis tokens (M_H).

    Raises:
        NotImplementedError: Full logic lands in Sprint 4.
    """
    del explanation
    logger.debug("hypothesis_mass skeleton called")
    raise NotImplementedError("Artifact analysis will be implemented in Sprint 4")


def premise_sensitivity(
    model: object,
    premises: list[str],
    hypotheses: list[str],
    *,
    n_random_premises: int = 5,
) -> list[float]:
    """Average drop in predicted-class probability after random premise swaps.

    Raises:
        NotImplementedError: Full logic lands in Sprint 4.
    """
    del model, premises, hypotheses, n_random_premises
    logger.debug("premise_sensitivity skeleton called")
    raise NotImplementedError("Artifact analysis will be implemented in Sprint 4")
