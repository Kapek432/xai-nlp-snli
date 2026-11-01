"""Hard time limits and immutable resume for new diagnostic integration pilots."""

import fcntl
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import ig_pilot_controller as controller


def inputs():
    return (
        {
            "pilot_id": "test",
            "runtime": {},
            "jobs": [{"model_index": 0, "example_index": 0}],
            "case_timeout_seconds": 0.05,
        },
        {"models": [{"variant": "test"}]},
    )


def test_real_timeout_resume_and_changed_bytes(tmp_path, monkeypatch):
    pilot, base = inputs()
    original = subprocess.run

    def slow(command, **kwargs):
        return original([sys.executable, "-c", "import time; time.sleep(5)"], **kwargs)

    monkeypatch.setattr(controller.subprocess, "run", slow)
    directory = tmp_path / "results"
    status = controller.run_cases(pilot, base, directory, Path("worker.py"), tmp_path)
    assert status["all_cases_attempted"] and status["numerically_passed_cases"] == 0
    path = directory / "case-0.json"
    saved = path.read_bytes()
    assert json.loads(saved)["status"] == "timeout"

    def unexpected(*args, **kwargs):
        raise AssertionError("Saved case was repeated")

    monkeypatch.setattr(controller.subprocess, "run", unexpected)
    assert controller.run_cases(pilot, base, directory, Path("worker.py"), tmp_path) == status
    assert path.read_bytes() == saved
    path.write_bytes(saved + b" ")
    with pytest.raises(ValueError, match="changed"):
        controller.run_cases(pilot, base, directory, Path("worker.py"), tmp_path)


def test_second_controller_is_rejected(tmp_path):
    pilot, base = inputs()
    with (tmp_path / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            controller.run_cases(pilot, base, tmp_path, Path("worker.py"), tmp_path)
