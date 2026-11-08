"""Signed comprehensiveness/sufficiency on aligned model-visible source occurrences."""

from __future__ import annotations

import math
from numbers import Real
from time import perf_counter
from typing import Any

from common.interface import Explanation, PredictProbaModel, TextBatch
from common.perturbations import Ranking, Removal, perturb_input, top_k_indices
from explain.perturbation_context import (
    PerturbationContext,
    prepare_context,
    probabilities,
    validate_inputs,
)

RemovalStrategy = Removal
Metric = str


def _validate_settings(k_percents, removal, mask_token, ranking, batch_size, model):
    if not isinstance(k_percents, list) or not k_percents:
        raise ValueError("k_percents must be a nonempty list")
    if any(
        isinstance(k, bool) or not isinstance(k, Real) or not math.isfinite(k) or not 0 <= k <= 100
        for k in k_percents
    ):
        raise ValueError("Percentages must be finite numbers in [0,100]")
    values = [float(k) for k in k_percents]
    if len(set(values)) != len(values):
        raise ValueError("k_percents cannot contain duplicates")
    if removal not in {"delete", "mask"} or ranking not in {"signed", "absolute"}:
        raise ValueError("Invalid removal strategy or ranking")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if removal == "mask":
        if mask_token is None:
            mask_token = getattr(getattr(model, "tokenizer", None), "mask_token", None)
        if not isinstance(mask_token, str) or not mask_token.strip():
            raise ValueError("An explicit or native nonblank mask token is required")
    return values, mask_token if removal == "mask" else None


def _validate_explanation(
    explanation: Explanation, context: PerturbationContext, model: PredictProbaModel
) -> None:
    dataset = getattr(model, "dataset_id", None)
    if dataset is not None and explanation.task != dataset:
        raise ValueError("Explanation task does not match the model dataset")
    run_id = explanation.metadata.get("model_run_id")
    if run_id is not None and run_id != getattr(model, "run_id", None):
        raise ValueError("Explanation belongs to a different model run")
    prediction = explanation.predicted_label
    label = getattr(model, "label_names", {}).get(context.predicted)
    if prediction is not None and prediction != context.predicted and prediction != label:
        raise ValueError("Explanation prediction no longer matches the original model prediction")
    if len(explanation.attributions) != len(context.words):
        raise ValueError("Explanation must cover exactly all model-visible word occurrences")
    for attribution, word in zip(explanation.attributions, context.words, strict=True):
        if (
            attribution.kind != "token"
            or type(attribution.start) is not int
            or type(attribution.end) is not int
            or (attribution.word, attribution.segment, attribution.start, attribution.end)
            != (word.text, word.segment, word.start, word.end)
        ):
            raise ValueError("Explanation words, segments and offsets do not match visible input")
        if not isinstance(attribution.importance, Real) or not math.isfinite(
            attribution.importance
        ):
            raise ValueError("Importance scores must be finite real numbers")


def _evaluate(
    model: PredictProbaModel,
    texts: TextBatch,
    explanations: list[Explanation],
    *,
    k_percents: list[float],
    removal: RemovalStrategy,
    mask_token: str | None,
    ranking: Ranking,
    batch_size: int,
    metrics: tuple[Metric, ...],
) -> list[dict[str, Any]]:
    validate_inputs(texts, None)
    if len(texts) != len(explanations):
        raise ValueError("Inputs and explanations must have the same length")
    values, mask_token = _validate_settings(
        k_percents, removal, mask_token, ranking, batch_size, model
    )
    records = []
    for index, (item, explanation) in enumerate(zip(texts, explanations, strict=True)):
        started = perf_counter()
        target = explanation.metadata.get("target_index")
        validate_inputs([], target)
        context = prepare_context(model, item, target)
        _validate_explanation(explanation, context, model)
        original = float(context.original_probabilities[context.target])
        # Keep original input/probability for no-op endpoints, including truncated inputs.
        cache = {item: original}
        pending = {}
        plans = []
        for k in values:
            selected = top_k_indices(explanation.importances(), k, ranking=ranking)
            variants = {}
            for metric in metrics:
                keep_only = metric == "sufficiency"
                changed = len(selected) < len(context.words) if keep_only else bool(selected)
                perturbed = (
                    perturb_input(
                        item,
                        selected,
                        removal=removal,
                        mask_token=mask_token,
                        keep_only=keep_only,
                        words=context.words,
                        visible_ends=context.visible_ends,
                    )
                    if changed
                    else item
                )
                variants[metric] = perturbed
                if perturbed not in cache:
                    pending[perturbed] = None
            plans.append((k, selected, variants))
        inputs = list(pending)
        for start in range(0, len(inputs), batch_size):
            batch = inputs[start : start + batch_size]
            predicted = probabilities(model, batch, classes=len(context.original_probabilities))
            cache.update(zip(batch, predicted[:, context.target].tolist(), strict=True))
        elapsed = perf_counter() - started
        for k, selected, variants in plans:
            record = {
                "example_index": index,
                "method": explanation.method,
                "explanation_seed": explanation.metadata.get("seed"),
                "model_name": explanation.model_name,
                "model_run_id": getattr(model, "run_id", None),
                "task": explanation.task,
                "target_index": context.target,
                "predicted_label": context.predicted,
                "k_percent": k,
                "visible_n": len(context.words),
                "selected_n": len(selected),
                "selected_indices": selected,
                "effective_k_percent": 100 * len(selected) / len(context.words)
                if context.words
                else 0,
                "removal": removal,
                "mask_token": mask_token,
                "ranking": ranking,
                "original_target_probability": original,
                "input_coverage": context.coverage,
                "visible_source_ends": context.visible_ends,
                # Shared cost for this example/all k, not an additive cost per k.
                "example_elapsed_seconds": elapsed,
            }
            for metric, perturbed in variants.items():
                record[metric] = original - cache[perturbed]
                prefix = "removed" if metric == "comprehensiveness" else "retained"
                record[f"{prefix}_target_probability"] = cache[perturbed]
            records.append(record)
    return records


def evaluate_faithfulness(
    model: PredictProbaModel,
    texts: TextBatch,
    explanations: list[Explanation],
    *,
    k_percents: list[float],
    removal: RemovalStrategy = "delete",
    mask_token: str | None = None,
    ranking: Ranking = "signed",
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Compute both signed probability drops once per original example/k pair.

    Args:
        model: Normalized probability model used to generate the explanations.
        texts: Original homogeneous inputs aligned with explanations.
        explanations: Complete ordered visible-word attributions, with source offsets.
            metadata.target_index fixes the explained class; otherwise original argmax.
        k_percents: Unique nonempty percentages in [0,100]; top-k uses ceil and stable ties.
        removal: Delete selected occurrences or replace them with textual markers.
        mask_token: Explicit marker or native tokenizer mask_token; required for mask.
        ranking: Signed descending scores or explicitly chosen absolute importance.
        batch_size: Maximum distinct perturbations passed to predict_proba together.

    Returns:
        Flat records with indices, selection/provenance, original/removed/retained
        probabilities, comp/suff and shared per-example evaluation time. Higher comp
        and lower suff are desirable; negative values are retained. Metrics quantify
        this model under potentially out-of-distribution text perturbations.

    Raises:
        ValueError: If settings, probability output or explanation alignment are invalid.
    """
    return _evaluate(
        model,
        texts,
        explanations,
        k_percents=k_percents,
        removal=removal,
        mask_token=mask_token,
        ranking=ranking,
        batch_size=batch_size,
        metrics=("comprehensiveness", "sufficiency"),
    )


def _summaries(records: list[dict[str, Any]], count: int, metric: Metric) -> list[dict[str, float]]:
    result = [{} for _ in range(count)]
    for record in records:
        k = record["k_percent"]
        key = f"k_{int(k) if k.is_integer() else k}"
        result[record["example_index"]][key] = record[metric]
    return result


def comprehensiveness(
    model: PredictProbaModel,
    texts: TextBatch,
    explanations: list[Explanation],
    *,
    k_percents: list[float],
    removal: RemovalStrategy = "delete",
    mask_token: str | None = None,
    ranking: Ranking = "signed",
    batch_size: int = 32,
) -> list[dict[str, float]]:
    """Measure signed drops after removing top-k visible occurrences; larger is desirable.

    Args:
        model: Probability model used for the explanations.
        texts: Original inputs aligned with explanations.
        explanations: Complete visible-word attributions with offsets and optional target.
        k_percents: Unique percentages in [0,100], selecting ceil(k% of visible words).
        removal: Delete selected words or mask them.
        mask_token: Explicit or native textual marker when using mask.
        ranking: Descending signed scores, or absolute importance.
        batch_size: Bound on distinct perturbations in one probability call.

    Returns:
        One mapping per example, using keys such as k_1, k_50 or k_12.5.
        Negative drops remain negative; this is a text-perturbation metric.

    Raises:
        ValueError: If settings, probabilities or explanation alignment are invalid.
    """
    records = _evaluate(
        model,
        texts,
        explanations,
        k_percents=k_percents,
        removal=removal,
        mask_token=mask_token,
        ranking=ranking,
        batch_size=batch_size,
        metrics=("comprehensiveness",),
    )
    return _summaries(records, len(texts), "comprehensiveness")


def sufficiency(
    model: PredictProbaModel,
    texts: TextBatch,
    explanations: list[Explanation],
    *,
    k_percents: list[float],
    removal: RemovalStrategy = "delete",
    mask_token: str | None = None,
    ranking: Ranking = "signed",
    batch_size: int = 32,
) -> list[dict[str, float]]:
    """Measure signed drops after retaining only top-k content; smaller is desirable.

    Args:
        model: Probability model used for the explanations.
        texts: Original inputs aligned with explanations.
        explanations: Complete visible-word attributions with offsets and optional target.
        k_percents: Unique percentages in [0,100], selecting ceil(k% of visible words).
        removal: Delete complementary words or mask them.
        mask_token: Explicit or native textual marker when using mask.
        ranking: Descending signed scores, or absolute importance.
        batch_size: Bound on distinct perturbations in one probability call.

    Returns:
        One k_<percentage> mapping per example. Fixed source structural markers survive
        perturbations. Negative drops remain negative; k=100 returns exactly zero.

    Raises:
        ValueError: If settings, probabilities or explanation alignment are invalid.
    """
    records = _evaluate(
        model,
        texts,
        explanations,
        k_percents=k_percents,
        removal=removal,
        mask_token=mask_token,
        ranking=ranking,
        batch_size=batch_size,
        metrics=("sufficiency",),
    )
    return _summaries(records, len(texts), "sufficiency")
