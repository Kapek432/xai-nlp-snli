"""Adapt existing research explainers to one interactive API request."""

from __future__ import annotations

from common.interface import Explanation, PredictProbaModel, TextInput


def explain_interactive(
    model: PredictProbaModel,
    item: TextInput,
    method: str,
    *,
    target: int | None = None,
) -> Explanation:
    """Explain the predicted class with the first evaluation configuration.

    Full attributions are computed before the HTTP layer selects display top-k.
    Stochastic methods use seed 101; this is one example, not a research run.
    """
    from explain.attention import explain_attention_rollout
    from explain.grad_x_input import explain_grad_x_input
    from explain.ig import explain_ig
    from explain.lime_expl import explain_lime
    from explain.occlusion import explain_occlusion
    from explain.random_baseline import explain_random
    from explain.shap_expl import explain_shap

    context = {"task": model.dataset_id, "target": target}  # type: ignore[attr-defined]
    if method == "random":
        return explain_random([item], model=model, seed=101, **context)[0]
    functions = {
        "ig": (explain_ig, {"n_steps": 50, "backend": "captum"}),
        "grad_x_input": (explain_grad_x_input, {}),
        "occlusion": (explain_occlusion, {"batch_size": 8}),
        "lime": (explain_lime, {"num_samples": 500, "seed": 101, "batch_size": 8}),
        "shap": (explain_shap, {"max_evals": 2049, "seed": 101, "batch_size": 8}),
        "attention_rollout": (explain_attention_rollout, {}),
    }
    function, parameters = functions[method]
    return function(model, [item], **context, **parameters)[0]
