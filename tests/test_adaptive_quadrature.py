"""Analytical controls for adaptive vector integration and budget exhaustion."""

import math

import numpy as np
import pytest

from explain.quadrature import adaptive_simpson


def test_vector_polynomial_integral():
    value, info = adaptive_simpson(lambda x: np.array([4 * x**3, 6 * x**5]))
    np.testing.assert_allclose(value, [1, 1], atol=1e-5)
    assert info["converged"]


def test_sharp_peak_and_cancellation_do_not_hide_vector_error():
    def function(x):
        peak = math.exp(-(((x - 0.07) / 0.004) ** 2)) / (0.004 * math.sqrt(math.pi))
        return np.array([peak, -peak])

    value, info = adaptive_simpson(function, tolerance=1e-6, panels=32)
    np.testing.assert_allclose(value, [1, -1], atol=1e-6)
    assert info["converged"]
    assert info["evaluations"] > 129


def test_budget_exhaustion_is_explicit():
    _, info = adaptive_simpson(
        lambda x: np.array([math.exp(x)]), tolerance=1e-15, panels=1, max_evaluations=5
    )
    assert not info["converged"]
    assert info["evaluations"] == 5


def test_nonfinite_gradient_is_rejected():
    with pytest.raises(ValueError, match="Nonfinite"):
        adaptive_simpson(lambda x: np.array([np.nan]))
