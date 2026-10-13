"""Attention-rollout explanations for Transformer encoders."""

from __future__ import annotations

import logging

from common.interface import Explanation, TextBatch

logger = logging.getLogger(__name__)


def explain_attention_rollout(
    model: object,
    texts: TextBatch,
    *,
    model_name: str = "model",
    task: str = "sst2",
) -> list[Explanation]:
    """Compute attention-rollout token importances from encoder attentions.

    Args:
        model: Transformer model that can return attentions.
        texts: Sentences or NLI pairs.
        model_name: Stored on the explanation.
        task: Task label stored on the explanation.

    Returns:
        One ``Explanation`` per input example.

    Raises:
        NotImplementedError: Full logic lands in Sprint 3.
    """
    del model, texts, model_name, task
    logger.debug("explain_attention_rollout skeleton called")
    raise NotImplementedError("Attention rollout will be implemented in Sprint 3")
