"""Explicit GPU requests must not be silently reported as CPU verification."""

import pytest
import torch

from scripts.verify_ig import main, resolve_device


def test_explicit_cuda_request_fails_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")


def test_cpu_request_does_not_depend_on_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("cpu") == torch.device("cpu")


def test_gpu_cli_fails_before_creating_results_without_cuda(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        main(["--device", "cuda", "--compare-cpu", "--results-dir", str(tmp_path / "results")])
    assert not (tmp_path / "results").exists()
