"""Integrated Gradients on embeddings with own and Captum midpoint integration."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Literal

import torch
from torch import Tensor

from common.interface import Explanation, PredictProbaModel, TextBatch, TextInput
from common.perturbations import input_words
from common.words import Aggregation, aggregate_token_scores
from neural.attribution import GradientModel

IgBackend = Literal["own", "captum"]
Score = Literal["logit", "probability"]


def _integrate(
    forward: Callable[[Tensor], Tensor],
    actual: Tensor,
    baseline: Tensor,
    *,
    backend: IgBackend,
    n_steps: int,
) -> Tensor:
    if backend == "captum":
        from captum.attr import IntegratedGradients

        return (
            IntegratedGradients(forward)
            .attribute(
                actual,
                baselines=baseline,
                n_steps=n_steps,
                method="riemann_middle",
                internal_batch_size=1,
            )
            .detach()
        )
    displacement = actual - baseline
    gradient_sum = torch.zeros_like(actual)
    for step in range(n_steps):
        alpha = (step + 0.5) / n_steps
        interpolated = (baseline + alpha * displacement).detach().requires_grad_()
        gradient = torch.autograd.grad(forward(interpolated).sum(), interpolated)[0]
        gradient_sum += gradient.detach()
    return displacement * (gradient_sum / n_steps)


def _explain_one(
    model: GradientModel,
    item: TextInput,
    *,
    backend: IgBackend,
    n_steps: int,
    target: int | None,
    model_name: str,
    task: str,
    score: Score,
    aggregation: Aggregation,
) -> Explanation:
    started = perf_counter()
    batch = model.encode_for_attribution([item])  # type: ignore[arg-type]
    actual, baseline = model.attribution_embeddings(batch)
    with torch.no_grad():
        original_logits = model.attribution_logits(actual, batch)
    predicted = int(original_logits[0].argmax())
    target_index = predicted if target is None else target
    if not 0 <= target_index < original_logits.shape[1]:
        raise ValueError("Target class index is outside the model label schema")

    def forward(embedded: Tensor) -> Tensor:
        logits = model.attribution_logits(embedded, batch)
        return (logits.softmax(-1) if score == "probability" else logits)[:, target_index]

    raw = _integrate(forward, actual, baseline, backend=backend, n_steps=n_steps)
    with torch.no_grad():
        output_delta = float((forward(actual) - forward(baseline)).item())
    attribution_sum = float(raw.sum())
    token_scores = raw.sum(dim=-1)[0].tolist()
    token_words = batch.token_words[0]
    attributions = aggregate_token_scores(
        batch.source_words[0] if batch.source_words is not None else input_words(item),
        token_scores,
        offsets=[(word.start, word.end) if word is not None else (0, 0) for word in token_words],
        segments=[word.segment if word is not None else None for word in token_words],
        special_mask=batch.special_mask[0].tolist(),
        aggregation=aggregation,
        projection=batch.word_projection,
        complete_words=batch.complete_words[0] if batch.complete_words is not None else None,
    )
    return Explanation(
        attributions,
        "ig",
        model_name,
        task,
        predicted_label=predicted,
        metadata={
            "backend": backend,
            "n_steps": n_steps,
            "baseline": "pad",
            "integration_method": "riemann_middle",
            "target_index": target_index,
            "score": score,
            "aggregation": aggregation,
            "word_projection": batch.word_projection,
            "output_delta": output_delta,
            "attribution_sum": attribution_sum,
            # Completeness uses raw attribution before word aggregation or normalization.
            "convergence_delta": attribution_sum - output_delta,
            "input_coverage": batch.coverage[0],
            "elapsed_seconds": perf_counter() - started,
        },
    )


@torch.enable_grad()
def explain_ig(
    model: PredictProbaModel,
    texts: TextBatch,
    *,
    backend: IgBackend = "captum",
    n_steps: int = 50,
    target: int | None = None,
    model_name: str = "model",
    task: str = "sst2",
    score: Score = "logit",
    aggregation: Aggregation = "sum",
) -> list[Explanation]:
    """Explain a fixed original class using embedding-space Integrated Gradients.

    Args:
        model: Gradient-capable model exposing the shared neural attribution adapter.
        texts: Sentences or NLI pairs. Each example is processed independently.
        backend: Own midpoint quadrature or Captum with the same midpoint rule.
        n_steps: Positive number of integration points.
        target: Class index; by default the prediction of each unperturbed example.
        model_name: Model identifier stored on the explanation.
        task: Dataset identifier stored on the explanation.
        score: Explain logits or class probabilities.
        aggregation: Word aggregation; completeness always uses raw embedding attribution.

    Returns:
        Explanations with visible source spans, fixed target and completeness diagnostics.

    Raises:
        TypeError: If the model lacks the gradient adapter.
        ValueError: If backend, steps, target, score or aggregation are invalid.
    """
    if backend not in {"own", "captum"} or type(n_steps) is not int or n_steps < 1:
        raise ValueError("Invalid IG backend or number of steps")
    if target is not None and (type(target) is not int or target < 0):
        raise ValueError("Target must be a nonnegative class index")
    if score not in {"logit", "probability"} or aggregation not in {"sum", "mean", "max"}:
        raise ValueError("Invalid output score or aggregation")
    if not isinstance(model, GradientModel):
        raise TypeError("Integrated Gradients requires a gradient-capable model adapter")
    return [
        _explain_one(
            model,
            item,
            backend=backend,
            n_steps=n_steps,
            target=target,
            model_name=model_name,
            task=task,
            score=score,
            aggregation=aggregation,
        )
        for item in texts
    ]
