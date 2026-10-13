"""SHAP text explanations."""

from __future__ import annotations

import logging

from common.interface import Explanation, PredictProbaModel, TextBatch

logger = logging.getLogger(__name__)


def explain_shap(
    model: PredictProbaModel,
    texts: TextBatch,
    *,
    max_evals: int = 200,
    model_name: str = "model",
    task: str = "sst2",
) -> list[Explanation]:
    """Explain predictions with a text masker SHAP explainer.

    Args:
        model: Black-box model with ``predict_proba``.
        texts: Sentences or NLI pairs.
        max_evals: SHAP evaluation budget per example.
        model_name: Stored on the explanation.
        task: Task label stored on the explanation.

    Returns:
        One ``Explanation`` per input example.

    Raises:
        NotImplementedError: Full logic lands in Sprint 3.
    """
    del model, texts, max_evals, model_name, task
    logger.debug("explain_shap skeleton called")
    raise NotImplementedError("SHAP will be implemented in Sprint 3")
