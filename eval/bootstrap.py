"""Pointwise percentile intervals, resampling observations or paired ID-level differences."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real

import numpy as np

from eval.explanation_store import digest


def bootstrap_mean(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    batch_size: int = 128,
) -> dict:
    """Estimate a mean and conditional pointwise percentile bootstrap interval.

    Args:
        values: At least two finite one-dimensional observations, one per sampling unit.
        n_resamples: Positive number of with-replacement samples, each of original size.
        confidence: Confidence level strictly between zero and one.
        seed: Nonnegative seed of a local PCG64, independent of global RNG state.
        batch_size: Maximum resamples per allocation; the random stream is unchanged.

    Returns:
        Estimate, interval, sample/resample counts, settings and degeneracy flag.
        This empirical interval assumes independent sampling units; repeated model
        seeds are not additional examples. It is not a simultaneous confidence band.

    Raises:
        ValueError: If data or bootstrap settings are invalid.
    """
    if type(n_resamples) is not int or n_resamples < 1:
        raise ValueError("n_resamples must be a positive integer")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, Real)
        or not np.isfinite(confidence)
        or not 0 < confidence < 1
    ):
        raise ValueError("confidence must be finite and strictly between zero and one")
    if type(seed) is not int or seed < 0 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("seed must be nonnegative and batch_size positive")
    try:
        data = np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError) as error:
        raise ValueError("Observations must be finite real numbers") from error
    if data.ndim != 1 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError("At least two finite one-dimensional observations are required")
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = np.empty(n_resamples, dtype=np.float64)
    chunk = min(batch_size, max(1, 1_000_000 // len(data)))
    for start in range(0, n_resamples, chunk):
        count = min(chunk, n_resamples - start)
        indices = rng.integers(0, len(data), size=(count, len(data)))
        samples[start : start + count] = data[indices].mean(axis=1)
    alpha = (1 - confidence) / 2
    lower, upper = np.quantile(samples, [alpha, 1 - alpha], method="linear")
    return {
        "estimate": float(data.mean()),
        "lower": float(lower),
        "upper": float(upper),
        "n": len(data),
        "n_resamples": n_resamples,
        "confidence": float(confidence),
        "seed": seed,
        "rng": "PCG64",
        "ci_method": "percentile",
        "degenerate": bool(np.all(samples == samples[0])),
    }


def paired_mean_difference(
    left: Mapping[str, float],
    right: Mapping[str, float],
    *,
    intersection: bool = False,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    batch_size: int = 128,
) -> dict:
    """Bootstrap left-minus-right differences on matched IDs using shared draws.

    Args:
        left: One finite value per unique nonblank source ID for the left condition.
        right: Corresponding right-condition values.
        intersection: Explicitly allow different sets, reporting all excluded IDs.
        n_resamples: Positive number of paired resamples.
        confidence: Pointwise confidence level in (0,1).
        seed: Seed of the local generator.
        batch_size: Memory bound for resample generation.

    Returns:
        Mean-difference interval with direction, paired unit count and matching audit.
        The same example is kept paired by bootstrapping its difference directly.

    Raises:
        ValueError: If IDs, matching, data or bootstrap settings are invalid.
    """
    if (
        not isinstance(left, Mapping)
        or not isinstance(right, Mapping)
        or type(intersection) is not bool
    ):
        raise ValueError("Conditions must be ID mappings and intersection a boolean")
    for mapping in (left, right):
        if any(not isinstance(key, str) or not key.strip() for key in mapping):
            raise ValueError("IDs must be nonblank strings")
        try:
            values = np.asarray(list(mapping.values()), dtype=float)
        except (ValueError, TypeError) as error:
            raise ValueError("Paired observations must be finite numbers") from error
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("Paired observations must be finite numbers")
    if not intersection and set(left) != set(right):
        raise ValueError("Paired conditions must have identical ID sets")
    shared = sorted(set(left) & set(right))
    differences = [float(left[key]) - float(right[key]) for key in shared]
    result = bootstrap_mean(
        differences,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
        batch_size=batch_size,
    )
    return {
        **result,
        "direction": "left_minus_right",
        "paired_n": len(shared),
        "left_n": len(left),
        "right_n": len(right),
        "intersection": intersection,
        "paired_ids_sha256": digest(shared),
        "dropped_left_ids": sorted(set(left) - set(shared)),
        "dropped_right_ids": sorted(set(right) - set(shared)),
    }
