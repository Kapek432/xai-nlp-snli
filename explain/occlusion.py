"""Occurrence-level leave-one-out probability drops for a fixed original class."""

from __future__ import annotations

from time import perf_counter
from typing import Literal

from common.interface import Explanation, PredictProbaModel, TextBatch, TokenAttribution
from common.perturbations import perturb_input
from explain.perturbation_context import prepare_context, probabilities, validate_inputs

OcclusionMode = Literal["delete", "mask"]


def explain_occlusion(
    model: PredictProbaModel,
    texts: TextBatch,
    *,
    mode: OcclusionMode = "delete",
    mask_token: str | None = None,
    target: int | None = None,
    batch_size: int = 32,
    model_name: str = "model",
    task: str = "sst2",
) -> list[Explanation]:
    """Score each visible occurrence by its fixed-target probability drop.

    Args:
        model: Model with normalized predict_proba and optional visible-word adapter.
        texts: Sentences or NLI pairs.
        mode: Delete an occurrence or replace it with one textual mask marker.
        mask_token: Explicit marker, or native tokenizer mask_token when available.
        target: Fixed class; defaults to the original unperturbed prediction per input.
        batch_size: Maximum number of perturbations passed to predict_proba at once.
        model_name: Identifier stored on the explanation.
        task: Dataset label stored on the explanation.

    Returns:
        Explanations with signed drops; negative scores are retained. Re-encoding each
        perturbation may change token positions/masks; this is text-level occlusion.

    Raises:
        ValueError: If settings, target or model probability output are invalid.
    """
    validate_inputs(texts, target)
    if mode not in {"delete", "mask"} or type(batch_size) is not int or batch_size < 1:
        raise ValueError("Occlusion requires delete/mask and a positive batch size")
    if mode == "mask":
        if mask_token is None:
            mask_token = getattr(getattr(model, "tokenizer", None), "mask_token", None)
        if not isinstance(mask_token, str) or not mask_token.strip():
            raise ValueError("An explicit or native nonblank mask token is required")
    results = []
    for item in texts:
        started = perf_counter()
        context = prepare_context(model, item, target)
        original = float(context.original_probabilities[context.target])
        perturbed_scores = []
        for start in range(0, len(context.words), batch_size):
            items = [
                perturb_input(
                    item,
                    [i],
                    words=context.words,
                    visible_ends=context.visible_ends,
                    removal=mode,
                    mask_token=mask_token,
                )
                for i in range(start, min(start + batch_size, len(context.words)))
            ]
            values = probabilities(model, items, classes=len(context.original_probabilities))
            perturbed_scores.extend(values[:, context.target].tolist())
        results.append(
            Explanation(
                [
                    TokenAttribution(
                        word.text, original - value, word.segment, start=word.start, end=word.end
                    )
                    for word, value in zip(context.words, perturbed_scores, strict=True)
                ],
                "occlusion",
                model_name,
                task,
                predicted_label=context.predicted,
                metadata={
                    "mode": mode,
                    "mask_token": mask_token if mode == "mask" else None,
                    "target_index": context.target,
                    "score": "probability_drop",
                    "original_target_probability": original,
                    "perturbed_target_probabilities": perturbed_scores,
                    "batch_size": batch_size,
                    "model_run_id": getattr(model, "run_id", None),
                    "input_coverage": context.coverage,
                    "visible_source_ends": context.visible_ends,
                    "elapsed_seconds": perf_counter() - started,
                },
            )
        )
    return results
