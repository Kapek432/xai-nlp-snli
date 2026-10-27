"""Validation-only length sampling and trustworthy timing/resume of real XAI jobs."""

import json
from dataclasses import replace

import pandas as pd
import pytest

from tests.test_explanation_runs import project, run


def test_length_ranks_include_both_extremes_and_ignore_labels():
    from eval.cost_pilot import select_length_pilot

    frame = pd.DataFrame(
        {"text": ["a " * i for i in [5, 1, 8, 2, 7, 3, 6, 4]], "label": [0, 1] * 4}
    )
    selected = select_length_pilot(frame, "sst2", count=3)
    assert selected.pilot_source_index.tolist() == [1, 7, 2]  # lengths 1,4,8; floor rank 0,3,7
    assert selected.pilot_word_count.tolist() == [1, 4, 8]
    other = select_length_pilot(frame.assign(label=0), "sst2", count=3)
    assert selected.example_id.tolist() == other.example_id.tolist()
    assert selected.example_id.is_unique


def test_length_selection_keeps_pair_occurrences_and_rejects_short_pool():
    from eval.cost_pilot import select_length_pilot

    frame = pd.DataFrame(
        {"premise": ["a", "a a", "a"], "hypothesis": ["b", "b b", "b"], "label": [0, 1, 2]}
    )
    result = select_length_pilot(frame, "snli", count=3)
    assert result.pilot_source_index.tolist() == [0, 2, 1]
    assert result.example_id.is_unique
    for count in [0, True, 4]:
        with pytest.raises(ValueError):
            select_length_pilot(frame, "snli", count=count)


def pilot_project(tmp_path):
    root, config, request = project(tmp_path, transformer=True)
    request = replace(
        request,
        cohort_directory=root / "source/sst2",
        cost_pilot=True,
        diagnostic=True,
        limit=2,
        method="grad_x_input",
        method_seed=None,
    )
    return root, config, request


def test_real_pilot_is_validation_only_has_timings_and_reuses_them(tmp_path, monkeypatch):
    import eval.explanation_runs as module

    root, config, request = pilot_project(tmp_path)
    first = run(root, config, request)
    namespace = root / "results/experiments" / first["experiment_id"]
    rows = [json.loads(s) for s in (namespace / "examples.jsonl").read_text().splitlines()]
    assert first["purpose"] == "cost_pilot" and first["cohort_id"].startswith(
        "sst2/val-cost-pilot/"
    )
    assert first["cohort_complete"] is False and first["evaluated_n"] == 2
    for row in rows:
        assert ":val-cost:" in row["example_id"]
        timing = row["cost_measurement"]
        assert timing["explanation_seconds"] > 0 and timing["metrics_seconds"] > 0
        assert timing["process_peak_rss_bytes"] > 0
        assert timing["measurement_run_id"] == first["run_id"]
    monkeypatch.setattr(
        module, "_load_model", lambda *a: pytest.fail("No model on completed cache")
    )
    again = run(root, config, request)
    assert again["run_id"] == first["run_id"]
    assert rows == [json.loads(s) for s in (namespace / "examples.jsonl").read_text().splitlines()]


def test_pilot_requires_explicit_diagnostic_limit(tmp_path):
    root, config, request = pilot_project(tmp_path)
    for change in [{"diagnostic": False}, {"limit": None}, {"cohort_split": "slow"}]:
        with pytest.raises(ValueError):
            run(root, config, replace(request, **change))


def test_pilot_resume_preserves_first_measurement_after_interruption(tmp_path, monkeypatch):
    import eval.explanation_runs as module

    root, config, request = pilot_project(tmp_path)
    explain = module._explain
    calls = []

    def interrupted(*a, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return explain(*a, **kw)

    monkeypatch.setattr(module, "_explain", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(root, config, request)
    path = next((root / "results/experiments").glob("*/progress/examples/*.json"))
    before = path.read_bytes()
    monkeypatch.setattr(module, "_explain", explain)
    result = run(root, config, request)
    assert path.read_bytes() == before
    assert result["cost_profile"]["measurement_invocations_n"] == 2


def test_timing_corruption_is_rejected_even_with_recomputed_checksum(tmp_path):
    from eval.explanation_store import digest

    root, config, request = pilot_project(tmp_path)
    run(root, config, request)
    path = next((root / "results/experiments").glob("*/progress/examples/*.json"))
    value = json.loads(path.read_text())
    value["payload"]["cost_measurement"]["explanation_seconds"] = -1
    value["sha256"] = digest(value["payload"])
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="timing|measurement"):
        run(root, config, request)


def test_cost_cli_runs_in_a_fresh_process_and_reports_cpu_measurements(tmp_path):
    import subprocess
    import sys

    from common.config import PROJECT_ROOT

    root, config, request = pilot_project(tmp_path)
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/evaluate_explanations.py"),
        "--dataset",
        "sst2",
        "--family",
        "distilbert",
        "--checkpoint",
        str(request.checkpoint),
        "--training-manifest",
        str(request.training_manifest),
        "--cohort",
        str(request.cohort_directory),
        "--method",
        "attention_rollout",
        "--cost-pilot",
        "--diagnostic",
        "--limit",
        "2",
        "--torch-threads",
        "1",
        "--results-dir",
        str(root / "isolated-results"),
    ]
    process = subprocess.run(command, text=True, capture_output=True, check=True)
    status = json.loads(process.stdout)
    namespace = root / "isolated-results/experiments" / status["experiment_id"]
    result = json.loads((namespace / "summary.json").read_text())
    assert result["purpose"] == "cost_pilot" and result["cost_profile"]["example_n"] == 2
    from eval.published_jobs import load_published_job

    job = load_published_job(namespace)
    assert job.definition["parameters"]["cost_pilot"]["torch_threads"] == 1


def test_coordinator_executes_actual_worker_and_retains_verified_source_bindings(tmp_path):
    from common.config import PROJECT_ROOT
    from scripts.pilot_explanations import run_pilot_suite

    root, config, request = pilot_project(tmp_path)
    (root / "manifest.json").write_bytes(request.training_manifest.read_bytes())
    imports = root / "imports.json"
    imports.write_text(
        json.dumps(
            {
                "datasets": {
                    "sst2": {
                        "runs": [
                            {
                                "seed": 42,
                                "checkpoint_path": str(request.checkpoint),
                                "history_directory": str(root),
                            }
                        ]
                    }
                }
            }
        )
    )
    result = run_pilot_suite(
        PROJECT_ROOT,
        imports,
        root / "suite-results",
        datasets=["sst2"],
        methods=["random"],
        count=2,
        threads=1,
        data_root=root / "source",
    )
    assert result["complete"] and result["expected_jobs"] == 1
    assert result["jobs"][0]["evaluated_n"] == 2
    assert result["jobs"][0]["method_seed"] == 101
    assert result["jobs"][0]["cost_profile"]["measurement_invocations_n"] == 1


def test_coordinator_resolves_relative_paths_from_launch_directory(tmp_path, monkeypatch):
    from pathlib import Path

    from common.config import PROJECT_ROOT
    from scripts.pilot_explanations import run_pilot_suite

    root, config, request = pilot_project(tmp_path)
    (root / "manifest.json").write_bytes(request.training_manifest.read_bytes())
    imports = root / "imports.json"
    imports.write_text(
        json.dumps(
            {
                "datasets": {
                    "sst2": {
                        "runs": [
                            {
                                "seed": 42,
                                "checkpoint_path": str(request.checkpoint),
                                "history_directory": str(root),
                            }
                        ]
                    }
                }
            }
        )
    )
    monkeypatch.chdir(tmp_path)
    report = run_pilot_suite(
        PROJECT_ROOT,
        imports,
        Path("relative-results"),
        datasets=["sst2"],
        methods=["random"],
        count=2,
        threads=1,
        data_root=Path("project/source"),
    )
    assert report["complete"]
    assert (tmp_path / "relative-results/cost_pilot_summary.json").exists()
    assert Path(report["jobs"][0]["namespace"]).is_relative_to(tmp_path / "relative-results")


def test_coordinator_rejects_inventory_label_that_points_to_another_training_seed(tmp_path):
    from common.config import PROJECT_ROOT
    from scripts.pilot_explanations import run_pilot_suite

    root, config, request = pilot_project(tmp_path)
    manifest = json.loads(request.training_manifest.read_text())
    manifest["seed"] = 43
    (root / "manifest.json").write_text(json.dumps(manifest))
    imports = root / "imports.json"
    imports.write_text(
        json.dumps(
            {
                "datasets": {
                    "sst2": {
                        "runs": [
                            {
                                "seed": 42,
                                "checkpoint_path": str(request.checkpoint),
                                "history_directory": str(root),
                            }
                        ]
                    }
                }
            }
        )
    )
    with pytest.raises(ValueError, match="seed"):
        run_pilot_suite(
            PROJECT_ROOT,
            imports,
            root / "other-seed",
            datasets=["sst2"],
            methods=["random"],
            count=2,
            threads=1,
            data_root=root / "source",
        )
