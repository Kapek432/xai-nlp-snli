"""CUDA profiling synchronizes work and distinguishes device allocation from host RSS."""

import pytest
import torch


def test_cpu_profile_never_calls_cuda_and_cuda_profile_uses_explicit_device(monkeypatch):
    from eval.cost_pilot import device_peak_memory, reset_device_peak, synchronize_device

    events = []
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device: events.append(("sync", str(device)))
    )
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda device: events.append(("reset", str(device)))
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 123)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 456)
    synchronize_device(torch.device("cpu"))
    reset_device_peak(torch.device("cpu"))
    assert device_peak_memory(torch.device("cpu")) == {} and events == []
    device = torch.device("cuda:0")
    synchronize_device(device)
    reset_device_peak(device)
    assert events == [("sync", "cuda:0"), ("reset", "cuda:0")]
    assert device_peak_memory(device) == {
        "cuda_peak_allocated_bytes": 123,
        "cuda_peak_reserved_bytes": 456,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real CUDA required")
def test_real_cuda_cost_pilot_has_synchronized_positive_device_peaks(tmp_path):
    from dataclasses import replace

    from eval.explanation_runs import run_explanations
    from tests.test_cost_pilot import pilot_project

    root, config, request = pilot_project(tmp_path)
    request = replace(request, method="ig", ig_steps=4)
    result = run_explanations(root, root / "results", config, request, device=torch.device("cuda"))
    profile = result["cost_profile"]
    invocation = profile["invocations"][0]
    assert invocation["cuda_peak_allocated_bytes"] > 0
    assert invocation["cuda_peak_reserved_bytes"] >= invocation["cuda_peak_allocated_bytes"]
    assert profile["example_n"] == 2


def test_thread_override_is_accepted_for_regular_evaluation_workers(tmp_path, monkeypatch):
    from scripts import evaluate_explanations as cli
    from tests.test_explanation_runs import project

    root, config, request = project(tmp_path)
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "load_config", lambda: config)
    result = cli.main(
        [
            "--dataset",
            "sst2",
            "--family",
            "bilstm",
            "--checkpoint",
            str(request.checkpoint),
            "--training-manifest",
            str(request.training_manifest),
            "--cohort",
            str(request.cohort_directory),
            "--method",
            "random",
            "--method-seed",
            "101",
            "--diagnostic",
            "--limit",
            "1",
            "--torch-threads",
            "1",
            "--results-dir",
            str(root / "results"),
        ]
    )
    assert result["evaluated_n"] == 1
