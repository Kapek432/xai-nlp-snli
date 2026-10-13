"""Leave-one-out / occlusion baseline explanations."""

from __future__ import annotations

import logging
from typing import Literal

from common.interface import Explanation, PredictProbaModel, TextBatch

logger = logging.getLogger(__name__)

OcclusionMode = Literal["delete", "mask", "pad"]


def explain_occlusion(
    model: PredictProbaModel,
    texts: TextBatch,
    *,
    mode: OcclusionMode = "mask",
    model_name: str = "model",
    task: str = "sst2",
) -> list[Explanation]:
    """Score each word by the drop in predicted-class probability after occlusion.

    Args:
        model: Model with ``predict_proba``.
        texts: Sentences or NLI pairs.
        mode: How to remove a word (delete, mask token, or pad).
        model_name: Stored on the explanation.
        task: Task label stored on the explanation.

    Returns:
        One ``Explanation`` per input example.

    Raises:
        NotImplementedError: Full logic lands in Sprint 3.
    """
    del model, texts, mode, model_name, task
    logger.debug("explain_occlusion skeleton called")
    raise NotImplementedError("Occlusion will be implemented in Sprint 3")
