"""Numerical IG controls independent of faithfulness rankings and UI normalization."""

from dataclasses import asdict

import numpy as np
import torch

from explain.ig import _integrate, explain_ig


def validate_steps(steps):
    """Require an increasing distinct positive integer integration sweep."""
    if not steps or any(type(n) is not int or n < 1 for n in steps) or steps != sorted(set(steps)):
        raise ValueError("Steps must be distinct increasing positive integers")


def verify_wrapper(wrapper, example, steps, *, model_id, dataset_id):
    """Keep target, input, score and baseline fixed while varying only step count."""
    validate_steps(steps)
    native = wrapper.predict_proba([example])[0]
    batch = wrapper.encode_for_attribution([example])
    actual, baseline = wrapper.attribution_embeddings(batch)
    with torch.no_grad():
        embedded = wrapper.attribution_logits(actual, batch).softmax(-1)[0].cpu().numpy()
    np.testing.assert_allclose(native, embedded, atol=1e-5, rtol=1e-4)
    target = int(native.argmax())
    records = []
    for count in steps:
        outcomes = {
            backend: explain_ig(
                wrapper,
                [example],
                backend=backend,
                n_steps=count,
                target=target,
                model_name=model_id,
                task=dataset_id,
                score="logit",
                aggregation="sum",
            )[0]
            for backend in ("own", "captum")
        }
        own, captum = outcomes["own"], outcomes["captum"]

        def spans(result):
            return [(a.word, a.segment, a.start, a.end) for a in result.attributions]

        if spans(own) != spans(captum):
            raise ValueError("IG backends explain different source occurrences")
        np.testing.assert_allclose(own.importances(), captum.importances(), atol=1e-5, rtol=1e-4)
        for outcome in outcomes.values():
            meta = outcome.metadata
            numbers = [meta[k] for k in ("output_delta", "attribution_sum", "convergence_delta")]
            if not np.isfinite(numbers).all():
                raise ValueError("Nonfinite IG numerical diagnostic")
            np.testing.assert_allclose(
                meta["convergence_delta"],
                meta["attribution_sum"] - meta["output_delta"],
                atol=1e-8,
                rtol=1e-6,
            )
        records.append(
            {
                "n_steps": count,
                "max_backend_difference": max(
                    (
                        abs(a - b)
                        for a, b in zip(own.importances(), captum.importances(), strict=True)
                    ),
                    default=0.0,
                ),
                **{backend: asdict(result) for backend, result in outcomes.items()},
            }
        )
    return {
        "model_id": model_id,
        "dataset_id": dataset_id,
        "training_run_id": getattr(wrapper, "run_id", None),
        "example": example,
        "target_index": target,
        "native_embedding_max_probability_difference": float(np.max(np.abs(native - embedded))),
        "structural_embedding_max_displacement": float(
            (actual - baseline)
            .masked_select(batch.special_mask.unsqueeze(-1).expand_as(actual))
            .abs()
            .max()
        )
        if batch.special_mask.any()
        else 0.0,
        "records": records,
    }


def analytical_control(steps):
    """Compare raw IG with closed-form affine and quartic embedding functions."""
    validate_steps(steps)
    result = {"linear_expected": [4.0, 6.0], "linear": [], "quartic": []}
    for name, power, values in [("linear", 1, [2.0, 3.0]), ("quartic", 4, [1.0, 2.0])]:
        actual = torch.tensor(values, dtype=torch.float64).reshape(1, 2, 1)
        baseline = torch.zeros_like(actual)

        def forward(x):
            return 2 * x.pow(power).sum(dim=(1, 2)) + 1

        exact = 2 * actual.pow(power)
        delta = float((forward(actual) - forward(baseline)).item())
        for count in steps:
            raw = {
                backend: _integrate(forward, actual, baseline, backend=backend, n_steps=count)
                for backend in ("own", "captum")
            }
            record = {
                "n_steps": count,
                "max_backend_difference": float((raw["own"] - raw["captum"]).abs().max()),
                "max_exact_error": float((raw["own"] - exact).abs().max()),
                "absolute_delta": abs(float(raw["own"].sum()) - delta),
            }
            if name == "linear":
                np.testing.assert_allclose(raw["own"], exact, atol=1e-12, rtol=0)
            np.testing.assert_allclose(raw["own"], raw["captum"], atol=1e-10, rtol=1e-8)
            result[name].append(record)
    return result
