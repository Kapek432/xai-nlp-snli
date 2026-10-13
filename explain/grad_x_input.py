"""Gradient times input baseline explanations."""

from __future__ import annotations

import logging

from common.interface import Explanation, PredictProbaModel, TextBatch

logger = logging.getLogger(__name__)


def explain_grad_x_input(
    model: PredictProbaModel,
    texts: TextBatch,
    *,
    target: int | None = None,
    model_name: str = "model",
    task: str = "sst2",
) -> list[Explanation]:
    """Compute gradient x embedding attributions.

    Args:
        model: Gradient-capable model wrapper.
        texts: Sentences or NLI pairs.
        target: Class index to explain; defaults to the predicted class.
        model_name: Stored on the explanation.
        task: Task label stored on the explanation.

    Returns:
        One ``Explanation`` per input example.

    Raises:
        NotImplementedError: Full logic lands in Sprint 3.
    """
    del model, texts, target, model_name, task
    logger.debug("explain_grad_x_input skeleton called")
    raise NotImplementedError("Gradient x input will be implemented in Sprint 3")
