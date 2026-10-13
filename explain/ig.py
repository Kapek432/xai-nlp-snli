"""Integrated Gradients explanations (own implementation and Captum backend)."""

from __future__ import annotations

import logging
from typing import Literal

from common.interface import Explanation, PredictProbaModel, TextBatch

logger = logging.getLogger(__name__)

IgBackend = Literal["own", "captum"]


def explain_ig(
    model: PredictProbaModel,
    texts: TextBatch,
    *,
    backend: IgBackend = "captum",
    n_steps: int = 50,
    target: int | None = None,
    model_name: str = "model",
    task: str = "sst2",
) -> list[Explanation]:
    """Compute Integrated Gradients attributions for a batch of texts.

    Args:
        model: Model exposing ``predict_proba`` (gradient-capable wrapper in later sprints).
        texts: Sentences or NLI pairs.
        backend: ``own`` for the project implementation, ``captum`` for Captum.
        n_steps: Number of Riemann-sum steps along the IG path.
        target: Class index to explain; defaults to the predicted class.
        model_name: Stored in explanation metadata.
        task: Task label stored on the explanation.

    Returns:
        One ``Explanation`` per input example.

    Raises:
        NotImplementedError: Full logic lands in Sprint 3.
    """
    del model, texts, backend, n_steps, target, model_name, task
    logger.debug("explain_ig skeleton called")
    raise NotImplementedError("Integrated Gradients will be implemented in Sprint 3")
