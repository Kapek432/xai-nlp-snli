"""Random importance baseline for faithfulness sanity checks."""

from __future__ import annotations

import logging

from common.interface import Explanation, TextBatch

logger = logging.getLogger(__name__)


def explain_random(
    texts: TextBatch,
    *,
    seed: int = 42,
    model_name: str = "none",
    task: str = "sst2",
) -> list[Explanation]:
    """Assign random importances to words.

    Args:
        texts: Sentences or NLI pairs (used only to obtain word tokens).
        seed: RNG seed for reproducibility.
        model_name: Stored on the explanation.
        task: Task label stored on the explanation.

    Returns:
        One ``Explanation`` per input example.

    Raises:
        NotImplementedError: Full logic lands in Sprint 3.
    """
    del texts, seed, model_name, task
    logger.debug("explain_random skeleton called")
    raise NotImplementedError("Random baseline will be implemented in Sprint 3")
