"""Permutation SHAP over native visible source-word occurrence coalitions."""

from __future__ import annotations

import hashlib
import json
from threading import RLock
from time import perf_counter
from typing import Literal

import numpy as np
import shap

from common.interface import Explanation, PredictProbaModel, TextBatch, TokenAttribution
from common.perturbations import perturb_input
from explain.perturbation_context import prepare_context, probabilities, validate_inputs

# SHAP currently seeds/shuffles global NumPy state. Serialize our own callers and
# restore that state even on errors; unrelated threads using np.random need their own isolation.
_SHAP_RNG_LOCK = RLock()


def explain_shap(
    model: PredictProbaModel,
    texts: TextBatch,
    *,
    max_evals: int = 200,
    seed: int = 101,
    target: int | None = None,
    mode: Literal["delete", "mask"] = "delete",
    mask_token: str | None = None,
    batch_size: int = 32,
    model_name: str = "model",
    task: str = "sst2",
) -> list[Explanation]:
    """Estimate signed Shapley values for a fixed target probability.

    Args:
        model: Native probability adapter, optionally exposing visible-word metadata.
        texts: Original strings or premise/hypothesis pairs, never joined together.
        max_evals: Per-example coalition budget; at least 2*n+1 for n visible words.
        seed: Nonnegative seed, combined with task and input for stable per-input sampling.
        target: Fixed class index, defaulting to the original prediction.
        mode: Delete absent occurrences or replace them with a textual marker.
        mask_token: Explicit nonblank marker or the native tokenizer's mask token.
        batch_size: Maximum distinct native texts in one probability call.
        model_name: Stored model identifier.
        task: Stored dataset identifier and part of the random seed key.

    Returns:
        Occurrence-level values for PermutationExplainer with one all-zero
        Independent background and identity link. Base value is the probability
        when all visible words are absent; structural tokens remain. Finite
        permutations approximate Shapley values, not conditional language-model SHAP.

    Raises:
        ValueError: If settings, target, probabilities or budget are invalid.
        FloatingPointError: If SHAP returns nonfinite values.
    """
    validate_inputs(texts, target)
    if type(max_evals) is not int or max_evals < 1 or type(seed) is not int or seed < 0:
        raise ValueError("SHAP requires a positive integer budget and nonnegative integer seed")
    if type(batch_size) is not int or batch_size < 1 or mode not in {"delete", "mask"}:
        raise ValueError("SHAP requires a positive batch size and delete/mask mode")
    if mode == "mask":
        if mask_token is None:
            mask_token = getattr(getattr(model, "tokenizer", None), "mask_token", None)
        if not isinstance(mask_token, str) or not mask_token.strip():
            raise ValueError("An explicit or native nonblank mask token is required")
    results = []
    for item in texts:
        started = perf_counter()
        context = prepare_context(model, item, target)
        size = len(context.words)
        minimum = 2 * size + 1
        if size and max_evals < minimum:
            raise ValueError(
                f"SHAP max_evals={max_evals} is too small for {size} visible words; "
                f"minimum is 2*n+1 = {minimum}"
            )
        derived_seed = int.from_bytes(
            hashlib.sha256(
                json.dumps(["shap", seed, task, item], ensure_ascii=False).encode()
            ).digest()[:4],
            "big",
        )
        cache = {item: context.original_probabilities}

        def game(coalitions):
            variants = [
                item
                if np.all(row == 1)
                else perturb_input(
                    item,
                    np.flatnonzero(row == 0).tolist(),
                    removal=mode,
                    mask_token=mask_token,
                    words=context.words,
                    visible_ends=context.visible_ends,
                )
                for row in coalitions
            ]
            pending = list(dict.fromkeys(v for v in variants if v not in cache))
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                scores = probabilities(model, batch, classes=len(context.original_probabilities))
                cache.update(zip(batch, scores, strict=True))
            return np.array([cache[v][context.target] for v in variants])

        cycles = max_evals // minimum if size else 0
        original = float(context.original_probabilities[context.target])
        if size:
            with _SHAP_RNG_LOCK:
                state = np.random.get_state()
                try:
                    masker = shap.maskers.Independent(np.zeros((1, size)), max_samples=1)
                    explainer = shap.PermutationExplainer(game, masker, seed=derived_seed)
                    result = explainer(
                        np.ones((1, size)),
                        max_evals=max_evals,
                        batch_size=batch_size,
                        silent=True,
                    )
                finally:
                    np.random.set_state(state)
            values = np.asarray(result.values[0], dtype=float)
            base = float(result.base_values[0])
            if values.shape != (size,) or not np.isfinite([base, *values]).all():
                raise FloatingPointError("Nonfinite or malformed SHAP output")
        else:
            values, base = np.empty(0), original
        metadata = {
            "algorithm": "PermutationExplainer",
            "masker": "Independent/single_zero_background/word_occurrences",
            "link": "identity",
            "score": "probability",
            "seed": seed,
            "derived_seed": derived_seed,
            "rng": "MT19937/NumPy-global-save-restore",
            "rng_key": "sha256(shap,seed,task,input)[:4]",
            "max_evals": max_evals,
            "minimum_evals": minimum,
            "permutation_cycles": cycles,
            "coalition_evaluation_slots": cycles * minimum,
            "num_features": size,
            "mode": mode,
            "mask_token": mask_token if mode == "mask" else None,
            "batch_size": batch_size,
            "target_index": context.target,
            "base_value": base,
            "original_target_probability": original,
            "attribution_sum": float(values.sum()),
            "additivity_residual": original - base - float(values.sum()),
            "unique_model_queries": len(cache),
            "input_coverage": context.coverage,
            "visible_source_ends": context.visible_ends,
            "model_run_id": getattr(model, "run_id", None),
            "elapsed_seconds": perf_counter() - started,
        }
        if not size:
            metadata["fit_skipped"] = "no_visible_words"
        results.append(
            Explanation(
                [
                    TokenAttribution(w.text, float(value), w.segment, start=w.start, end=w.end)
                    for w, value in zip(context.words, values, strict=True)
                ],
                "shap",
                model_name,
                task,
                predicted_label=context.predicted,
                metadata=metadata,
            )
        )
    return results
