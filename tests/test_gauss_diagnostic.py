"""Analytical and independent Captum controls for the opt-in fixed Gauss rule."""

import numpy as np
import pytest
import torch
from captum.attr import IntegratedGradients

from explain.gauss_diagnostic import integrate_gauss, nodes_weights


@pytest.mark.parametrize("steps", [256, 1024])
def test_actual_pilot_rules_have_correct_moments(steps):
    nodes, weights = nodes_weights(steps)
    assert (nodes > 0).all() and (nodes < 1).all() and (weights > 0).all()
    for power in range(7):
        assert np.sum(weights * nodes**power) == pytest.approx(1 / (power + 1), abs=1e-12)
    assert not nodes.flags.writeable and not weights.flags.writeable


def test_polynomial_ig_is_exact_and_matches_captum():
    actual = torch.tensor([[[2.0], [3.0]]], dtype=torch.float64)
    baseline = torch.zeros_like(actual)

    def forward(x):
        return (x**3).sum((1, 2))

    own = integrate_gauss(forward, actual, baseline, 4)
    reference = IntegratedGradients(forward).attribute(
        actual, baselines=baseline, method="gausslegendre", n_steps=4, internal_batch_size=1
    )
    torch.testing.assert_close(own, actual**3, atol=1e-12, rtol=0)
    torch.testing.assert_close(own, reference, atol=1e-6, rtol=0)
    assert abs(float(own.sum()) - float(forward(actual)[0])) < 1e-12


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_invalid_gauss_step_counts_rejected(steps):
    with pytest.raises(ValueError):
        nodes_weights(steps)
