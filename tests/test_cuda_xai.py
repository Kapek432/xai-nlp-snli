"""Real CUDA exercises all seven XAI methods through native EN/PL transformer backends."""

import numpy as np
import pytest
import torch

from tests.test_transformer import tiny_wrapper


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA required")
@pytest.mark.parametrize("dataset", ["sst2", "snli", "polemo2", "cdsc_e"])
def test_cuda_xai_methods(dataset):
    from eval.faithfulness import evaluate_faithfulness
    from explain.attention import explain_attention_rollout
    from explain.grad_x_input import explain_grad_x_input
    from explain.ig import explain_ig
    from explain.lime_expl import explain_lime
    from explain.occlusion import explain_occlusion
    from explain.random_baseline import explain_random
    from explain.shap_expl import explain_shap

    model = tiny_wrapper(dataset, max_len=24)
    item = "good film" if dataset in {"sst2", "polemo2"} else ("a good", "film a")
    cpu = model.predict_proba([item])
    reference = explain_ig(model, [item], target=1, task=dataset, n_steps=4, backend="own")[0]
    model.device = torch.device("cuda")
    model.model.to(model.device)
    np.testing.assert_allclose(cpu, model.predict_proba([item]), atol=1e-5, rtol=1e-5)
    own = explain_ig(model, [item], target=1, task=dataset, n_steps=4, backend="own")[0]
    captum = explain_ig(model, [item], target=1, task=dataset, n_steps=4, backend="captum")[0]
    np.testing.assert_allclose(reference.importances(), own.importances(), atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(own.importances(), captum.importances(), atol=1e-5, rtol=1e-4)
    examples = [
        own,
        explain_grad_x_input(model, [item], target=1, task=dataset)[0],
        explain_attention_rollout(model, [item], target=1, task=dataset)[0],
        explain_lime(model, [item], target=1, task=dataset, num_samples=16)[0],
        explain_shap(model, [item], target=1, task=dataset, max_evals=32)[0],
        explain_occlusion(model, [item], target=1, task=dataset)[0],
        explain_random([item], model=model, target=1, task=dataset, seed=101)[0],
    ]
    for example in examples:
        assert example.words() == reference.words()
        assert np.isfinite(example.importances()).all()
        evaluate_faithfulness(model, [item], [example], k_percents=[0, 50, 100])
    assert all(parameter.grad is None for parameter in model.model.parameters())
