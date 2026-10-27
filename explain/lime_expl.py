"""LIME Ridge surrogates over native visible source-word occurrences and segments."""

from __future__ import annotations

import hashlib
import json
from numbers import Real
from time import perf_counter
from typing import Literal

import numpy as np
from lime.lime_base import LimeBase
from sklearn.linear_model import Ridge

from common.interface import Explanation, PredictProbaModel, TextBatch, TokenAttribution
from common.perturbations import perturb_input
from explain.perturbation_context import prepare_context, probabilities, validate_inputs


def _neighborhood(size: int, count: int, rng: np.random.RandomState) -> np.ndarray:
    data = np.ones((count, size), dtype=np.float64)
    removals = rng.randint(1, size + 1, size=count - 1)
    for index, number in enumerate(removals, start=1):
        data[index, rng.choice(size, number, replace=False)] = 0
    return data


def explain_lime(
    model: PredictProbaModel,
    texts: TextBatch,
    *,
    num_samples: int = 500,
    seed: int = 101,
    target: int | None = None,
    mode: Literal["delete", "mask"] = "delete",
    mask_token: str | None = None,
    kernel_width: float = 25.0,
    ridge_alpha: float = 1.0,
    batch_size: int = 32,
    model_name: str = "model",
    task: str = "sst2",
) -> list[Explanation]:
    """Fit a weighted local probability surrogate using occurrence-level binary features.

    Args:
        model: Native probability model, optionally exposing visible-word metadata.
        texts: Original sentences or NLI pairs; segments are never concatenated.
        num_samples: Neighborhood size including the original row; minimum two.
        seed: Nonnegative explanation seed; runner uses the declared 101/102/103.
        target: Fixed class index, defaulting to each original prediction.
        mode: Delete absent occurrences or replace each with a textual marker.
        mask_token: Explicit marker or native tokenizer mask_token when masking.
        kernel_width: Positive width of exp(-distance**2/(2*width**2)).
        ridge_alpha: Nonnegative Ridge regularization strength; intercept is fitted.
        batch_size: Maximum distinct perturbations in a probability call.
        model_name: Stored model identifier.
        task: Stored dataset identifier, also used in deterministic neighborhood keys.

    Returns:
        Signed coefficients in original word/segment order, with local fit diagnostics.
        Features represent individual visible occurrences, including repeated words.
        R-squared measures the sampled surrogate fit, not explanation correctness.

    Raises:
        ValueError: If settings, target, weights or probability output are invalid.
        FloatingPointError: If regression output is nonfinite.
    """
    validate_inputs(texts, target)
    if type(num_samples) is not int or num_samples < 2 or type(seed) is not int or seed < 0:
        raise ValueError("LIME requires at least two samples and a nonnegative integer seed")
    if type(batch_size) is not int or batch_size < 1 or mode not in {"delete", "mask"}:
        raise ValueError("LIME requires a positive batch size and delete/mask mode")
    for name, value in (("kernel_width", kernel_width), ("ridge_alpha", ridge_alpha)):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(value)
            or value < 0
            or (name == "kernel_width" and value == 0)
        ):
            raise ValueError(f"Invalid finite {name}")
    if mode == "mask":
        if mask_token is None:
            mask_token = getattr(getattr(model, "tokenizer", None), "mask_token", None)
        if not isinstance(mask_token, str) or not mask_token.strip():
            raise ValueError("An explicit or native nonblank mask token is required")
    results = []
    for item in texts:
        started = perf_counter()
        context = prepare_context(model, item, target)
        key = json.dumps(["lime", seed, task, item], ensure_ascii=False).encode()
        derived_seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
        metadata = {
            "seed": seed,
            "derived_seed": derived_seed,
            "rng": "MT19937/RandomState",
            "rng_key": "sha256(lime,seed,task,input)[:4]",
            "num_samples": num_samples,
            "kernel_width": float(kernel_width),
            "ridge_alpha": float(ridge_alpha),
            "distance": "cosine_binary_presence_times_100",
            "feature_selection": "none",
            "sampling": "uniform_removed_count_without_replacement",
            "regressor": "Ridge/cholesky/intercept",
            "target_index": context.target,
            "score": "local_probability_coefficient",
            "mode": mode,
            "mask_token": mask_token if mode == "mask" else None,
            "batch_size": batch_size,
            "model_run_id": getattr(model, "run_id", None),
            "input_coverage": context.coverage,
            "visible_source_ends": context.visible_ends,
            "num_features": len(context.words),
            "original_target_probability": float(context.original_probabilities[context.target]),
        }
        if not context.words:
            metadata.update(
                fit_skipped="no_visible_words",
                intercept=metadata["original_target_probability"],
                local_prediction=metadata["original_target_probability"],
                fit_r2=None,
                unique_model_queries=1,
            )
            attributions = []
        else:
            rng = np.random.RandomState(derived_seed)
            data = _neighborhood(len(context.words), num_samples, rng)
            distances = 100 * (1 - np.sqrt(data.mean(axis=1)))

            def kernel(values):
                with np.errstate(over="ignore", under="ignore"):
                    return np.exp(-0.5 * (values / kernel_width) ** 2)

            weights = kernel(distances)
            if not np.isfinite(weights).all() or np.count_nonzero(weights) < 2:
                raise ValueError("LIME kernel weights leave fewer than two usable samples")
            variants = [item] + [
                perturb_input(
                    item,
                    np.flatnonzero(row == 0).tolist(),
                    removal=mode,
                    mask_token=mask_token,
                    words=context.words,
                    visible_ends=context.visible_ends,
                )
                for row in data[1:]
            ]
            cache = {item: context.original_probabilities}
            pending = list(dict.fromkeys(value for value in variants if value not in cache))
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                labels = probabilities(model, batch, classes=len(context.original_probabilities))
                cache.update(zip(batch, labels, strict=True))
            labels = np.stack([cache[value] for value in variants])
            base = LimeBase(kernel_fn=kernel, random_state=rng)
            intercept, coefficients, fit_r2, local = base.explain_instance_with_data(
                data,
                labels,
                distances,
                context.target,
                len(context.words),
                feature_selection="none",
                model_regressor=Ridge(alpha=ridge_alpha, fit_intercept=True, solver="cholesky"),
            )
            coefficients = dict(coefficients)
            if set(coefficients) != set(range(len(context.words))):
                raise ValueError("LIME did not return every visible occurrence")
            if not np.isfinite([intercept, fit_r2, float(local[0]), *coefficients.values()]).all():
                raise FloatingPointError("Nonfinite LIME surrogate output")
            attributions = [
                TokenAttribution(
                    word.text, float(coefficients[i]), word.segment, start=word.start, end=word.end
                )
                for i, word in enumerate(context.words)
            ]
            metadata.update(
                intercept=float(intercept),
                local_prediction=float(local[0]),
                fit_r2=float(fit_r2),
                local_error=float(local[0]) - metadata["original_target_probability"],
                unique_model_queries=len(cache),
                neighborhood_sha256=hashlib.sha256(data.astype(np.uint8).tobytes()).hexdigest(),
            )
        metadata["elapsed_seconds"] = perf_counter() - started
        results.append(
            Explanation(
                attributions,
                "lime",
                model_name,
                task,
                predicted_label=context.predicted,
                metadata=metadata,
            )
        )
    return results
