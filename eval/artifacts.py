"""Hypothesis-artifact analysis for NLI explanations."""

from __future__ import annotations

import logging

from common.interface import Explanation

logger = logging.getLogger(__name__)


def hypothesis_mass(explanation: Explanation) -> float:
    """Compute the fraction of absolute importance assigned to hypothesis tokens.

    Args:
        explanation: Segment-labeled NLI explanation.

    Returns:
        Hypothesis importance mass divided by total importance mass.

    Raises:
        NotImplementedError: This function is a placeholder for a later project stage.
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
    """Measure predicted-class probability changes after premise swaps.

    Args:
        model: NLI model exposing class probabilities.
        premises: Original premises aligned with hypotheses.
        hypotheses: Hypotheses retained during premise swaps.
        n_random_premises: Number of replacement premises sampled per example.

    Returns:
        Average predicted-class probability drop for each original pair.

    Raises:
        NotImplementedError: This function is a placeholder for a later project stage.
    """
    del model, premises, hypotheses, n_random_premises
    logger.debug("premise_sensitivity skeleton called")
    raise NotImplementedError("Artifact analysis will be implemented in Sprint 4")
