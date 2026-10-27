"""Conditional example bootstrap and genuinely paired ID-level mean differences."""

import random

import numpy as np
import pytest

from eval.bootstrap import bootstrap_mean, paired_mean_difference


def test_constant_data_has_exact_mean_and_degenerate_interval():
    result = bootstrap_mean([0.25, 0.25, 0.25], n_resamples=1000)
    assert result["estimate"] == result["lower"] == result["upper"] == 0.25
    assert result["n"] == 3 and result["ci_method"] == "percentile"
    assert result["degenerate"] is True


def test_mean_interval_matches_direct_local_generator_resampling():
    values = np.array([-0.3, 0.0, 0.2, 0.8])
    seed, repeats = 19, 1001
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = values[rng.integers(0, len(values), size=(repeats, len(values)))].mean(axis=1)
    expected = np.quantile(draws, [0.025, 0.975], method="linear")
    result = bootstrap_mean(values, seed=seed, n_resamples=repeats)
    assert result["estimate"] == pytest.approx(values.mean())
    np.testing.assert_allclose([result["lower"], result["upper"]], expected)
    assert result["confidence"] == 0.95


def test_rng_is_local_reproducible_and_chunk_independent():
    random.seed(7)
    np.random.seed(9)
    python_before, numpy_before = random.getstate(), np.random.get_state()
    first = bootstrap_mean([0.1, -0.3, 0.9], seed=101, n_resamples=257, batch_size=1)
    second = bootstrap_mean([0.1, -0.3, 0.9], seed=101, n_resamples=257, batch_size=128)
    assert first == second
    assert random.getstate() == python_before
    after = np.random.get_state()
    np.testing.assert_array_equal(numpy_before[1], after[1])
    assert numpy_before[2:] == after[2:]


def test_perfectly_correlated_methods_have_zero_uncertainty_in_constant_difference():
    # Independent resampling of each method would spuriously widen this CI.
    left = {"x": 10.0, "y": 20.0, "z": 30.0}
    right = {"z": 29.0, "x": 9.0, "y": 19.0}
    result = paired_mean_difference(left, right)
    assert result["estimate"] == result["lower"] == result["upper"] == 1.0
    assert result["paired_n"] == 3 and result["direction"] == "left_minus_right"


def test_swapping_methods_reverses_delta_and_ci_and_id_order_does_not_matter():
    left, right = {"a": -0.1, "b": 0.8, "c": 0.1}, {"c": 0.4, "a": 0.2, "b": 0.5}
    first = paired_mean_difference(left, right, seed=5)
    reverse = paired_mean_difference(right, left, seed=5)
    assert first["estimate"] == pytest.approx(-reverse["estimate"])
    assert first["lower"] == pytest.approx(-reverse["upper"])
    assert first["upper"] == pytest.approx(-reverse["lower"])
    reordered = paired_mean_difference(dict(reversed(list(left.items()))), right, seed=5)
    assert first == reordered


def test_unmatched_ids_require_explicit_intersection_and_report_drops():
    left, right = {"a": 1.0, "b": 2.0, "c": 3.0}, {"b": 1.0, "c": 2.0, "d": 3.0}
    with pytest.raises(ValueError, match="ID|identical"):
        paired_mean_difference(left, right)
    result = paired_mean_difference(left, right, intersection=True)
    assert result["paired_n"] == 2 and result["left_n"] == result["right_n"] == 3
    assert result["dropped_left_ids"] == ["a"] and result["dropped_right_ids"] == ["d"]
    assert result["estimate"] == 1.0


@pytest.mark.parametrize(
    "values", [[], [1.0], [0.1, float("nan")], [0.0, float("inf")], [[1.0, 2.0]], ["x", "y"]]
)
def test_invalid_observations_are_rejected(values):
    with pytest.raises(ValueError):
        bootstrap_mean(values)


@pytest.mark.parametrize(
    "options",
    [
        {"n_resamples": 0},
        {"n_resamples": True},
        {"confidence": 0},
        {"confidence": 1},
        {"confidence": float("nan")},
        {"confidence": True},
        {"seed": -1},
        {"seed": True},
        {"batch_size": 0},
    ],
)
def test_invalid_bootstrap_settings_are_rejected(options):
    with pytest.raises(ValueError):
        bootstrap_mean([0.0, 1.0], **options)


def test_empty_or_singleton_pairs_and_invalid_ids_are_rejected():
    for left, right in [
        ({"a": 1.0}, {"a": 2.0}),
        ({"a": 1.0, "b": 2.0}, {"c": 1.0, "d": 2.0}),
        ({"": 1.0, "b": 2.0}, {"": 1.0, "b": 2.0}),
    ]:
        with pytest.raises(ValueError):
            paired_mean_difference(left, right, intersection=True)
