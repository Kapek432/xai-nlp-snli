"""Opt-in Gauss-Legendre IG reference; production midpoint defaults are unchanged."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=8)
def nodes_weights(steps):
    """Transform verified Legendre nodes and weights from [-1,1] to [0,1]."""
    if type(steps) is not int or steps < 1:
        raise ValueError("Gauss steps must be a positive integer")
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    nodes, weights = (nodes + 1) / 2, weights / 2
    if (
        not np.isfinite(nodes).all()
        or not np.isfinite(weights).all()
        or not (weights > 0).all()
        or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0)
    ):
        raise ValueError("Invalid Gauss quadrature rule")
    nodes.flags.writeable = weights.flags.writeable = False
    return nodes, weights


@torch.enable_grad()
def integrate_gauss(forward, actual, baseline, steps):
    """Integrate raw embedding gradients with a fixed rule, without normalizing scores."""
    nodes, weights = nodes_weights(steps)
    displacement = actual - baseline
    gradients = torch.zeros_like(actual)
    for alpha, weight in zip(nodes, weights, strict=True):
        embedded = (baseline + float(alpha) * displacement).detach().requires_grad_()
        gradient = torch.autograd.grad(forward(embedded).sum(), embedded)[0]
        gradients += float(weight) * gradient.detach()
    return displacement * gradients
