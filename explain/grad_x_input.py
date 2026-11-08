"""Signed gradient-times-input scores on native embedding coordinates."""

from __future__ import annotations

from time import perf_counter
from typing import Literal

import torch

from common.interface import Explanation, PredictProbaModel, TextBatch
from common.perturbations import input_words
from common.words import Aggregation, aggregate_token_scores
from explain.perturbation_context import validate_inputs
from neural.attribution import GradientModel


@torch.enable_grad()
def explain_grad_x_input(
    model: PredictProbaModel,
    texts: TextBatch,
    *,
    target: int | None = None,
    model_name: str = "model",
    task: str = "sst2",
    score: Literal["logit", "probability"] = "logit",
    aggregation: Aggregation = "sum",
) -> list[Explanation]:
    """Compute input times its local gradient, with structural tokens excluded.

    Args:
        model: Native gradient-capable adapter in evaluation mode.
        texts: Original sentences or NLI pairs, explained independently.
        target: Fixed class index; default is the original prediction per example.
        model_name: Identifier stored on the explanation.
        task: Dataset identifier.
        score: Differentiate logits or softmax probability of the target.
        aggregation: Sum/mean/max projection to source words, matching IG.

    Returns:
        Signed source-word attributions. This local derivative method does not
        integrate a path or assert completeness relative to a reference input.

    Raises:
        TypeError: If model lacks the shared gradient adapter.
        ValueError: If inputs, target, score or aggregation are invalid.
        FloatingPointError: If model outputs or content attributions are nonfinite.
    """
    validate_inputs(texts, target)
    if score not in {"logit", "probability"} or aggregation not in {"sum", "mean", "max"}:
        raise ValueError("Invalid output score or word aggregation")
    if not isinstance(model, GradientModel):
        raise TypeError("Gradient times input requires a gradient-capable model adapter")
    results = []
    for item in texts:
        started = perf_counter()
        batch = model.encode_for_attribution([item])
        actual, _ = model.attribution_embeddings(batch)
        embedded = actual.detach().requires_grad_()
        logits = model.attribution_logits(embedded, batch)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite model output")
        predicted = int(logits[0].argmax())
        chosen = predicted if target is None else target
        if chosen >= logits.shape[1]:
            raise ValueError("Target class index is outside the model label schema")
        output = (logits.softmax(-1) if score == "probability" else logits)[0, chosen]
        gradient = torch.autograd.grad(output, embedded)[0]
        raw = (embedded * gradient).detach().masked_fill(batch.special_mask.unsqueeze(-1), 0.0)
        if not bool(torch.isfinite(raw).all()):
            raise FloatingPointError("Nonfinite content attribution")
        token_words = batch.token_words[0]
        attributions = aggregate_token_scores(
            batch.source_words[0] if batch.source_words is not None else input_words(item),
            raw.sum(-1)[0].tolist(),
            offsets=[(w.start, w.end) if w is not None else (0, 0) for w in token_words],
            segments=[w.segment if w is not None else None for w in token_words],
            special_mask=batch.special_mask[0].tolist(),
            aggregation=aggregation,
            projection=batch.word_projection,
            complete_words=batch.complete_words[0] if batch.complete_words is not None else None,
        )
        results.append(
            Explanation(
                attributions,
                "grad_x_input",
                model_name,
                task,
                predicted_label=predicted,
                metadata={
                    "formula": "input_times_gradient",
                    "target_index": chosen,
                    "score": score,
                    "aggregation": aggregation,
                    "word_projection": batch.word_projection,
                    "raw_attribution_sum": float(raw.sum()),
                    "target_output": float(output.detach()),
                    "model_run_id": getattr(model, "run_id", None),
                    "input_coverage": batch.coverage[0],
                    "elapsed_seconds": perf_counter() - started,
                },
            )
        )
    return results
