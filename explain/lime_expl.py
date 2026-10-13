"""LIME text explanations."""

from __future__ import annotations

import logging

from common.interface import Explanation, PredictProbaModel, TextBatch

logger = logging.getLogger(__name__)


def explain_lime(
    model: PredictProbaModel,
    texts: TextBatch,
    *,
    num_samples: int = 500,
    model_name: str = "model",
    task: str = "sst2",
) -> list[Explanation]:
    """Explain predictions with LimeTextExplainer.

    Args:
        model: Black-box model with ``predict_proba``.
        texts: Sentences or NLI pairs.
        num_samples: Number of perturbed samples per example.
        model_name: Stored on the explanation.
        task: Task label stored on the explanation.

    Returns:
        One ``Explanation`` per input example.

    Raises:
        NotImplementedError: Full logic lands in Sprint 3.
    """
    del model, texts, num_samples, model_name, task
    logger.debug("explain_lime skeleton called")
    raise NotImplementedError("LIME will be implemented in Sprint 3")
