"""Statistical reports consume verified jobs without model loading or seed pooling."""

import json
from dataclasses import replace

import pytest

from eval.explanation_statistics import (
    analyze_jobs,
    compare_jobs,
    load_published_job,
    summarize_job,
)
from tests.test_explanation_runs import project, run


def paired_jobs(tmp_path, *, diagnostic=False):
    root, config, request = project(tmp_path)
    request = replace(request, diagnostic=diagnostic, limit=2 if diagnostic else None)
    a = run(root, config, request)
    b = run(root, config, replace(request, method="occlusion", method_seed=None))
    base = root / "results/experiments"
    return root, config, request, base / a["experiment_id"], base / b["experiment_id"]


def test_verified_single_job_has_conditional_ci_per_metric_k_and_strategy(tmp_path):
    root, config, request, a, b = paired_jobs(tmp_path)
    job = load_published_job(a)
    records = summarize_job(job, n_resamples=257, seed=17)
    assert len(records) == 12
    assert all(r["n"] == 4 for r in records)
    assert all(r["training_seed"] == 42 and r["method_seed"] == 101 for r in records)
    assert all(r["resampling_unit"] == "example_id" for r in records)
    assert all(r["conditional_on_checkpoint_and_method_seed"] is True for r in records)
    endpoint = next(
        r for r in records if r["metric"] == "comprehensiveness" and r["k_percent"] == 0
    )
    assert endpoint["estimate"] == endpoint["lower"] == endpoint["upper"] == 0


def test_paired_jobs_are_joined_on_ids_and_self_difference_is_exact_zero(tmp_path):
    root, config, request, a, b = paired_jobs(tmp_path)
    left, right = load_published_job(a), load_published_job(b)
    compared = compare_jobs(left, right, n_resamples=257, seed=11)
    assert len(compared["results"]) == 12
    assert all(
        r["paired_n"] == 4 and r["direction"] == "left_minus_right" for r in compared["results"]
    )
    self_pair = compare_jobs(left, left, n_resamples=257)
    assert all(r["estimate"] == r["lower"] == r["upper"] == 0 for r in self_pair["results"])
    assert {r["favorable_direction"] for r in compared["results"]} == {"positive", "negative"}


def test_full_vs_slow_requires_intersection_and_reports_exact_paired_n(tmp_path):
    root, config, request, a, b = paired_jobs(tmp_path)
    slow = run(root, config, replace(request, cohort_split="slow"))
    left = load_published_job(a)
    right = load_published_job(root / "results/experiments" / slow["experiment_id"])
    with pytest.raises(ValueError, match="ID|identical"):
        compare_jobs(left, right)
    result = compare_jobs(left, right, intersection=True)
    assert all(
        r["paired_n"] == 2 and r["left_n"] == 4 and r["right_n"] == 2 for r in result["results"]
    )
    assert all(len(r["dropped_left_ids"]) == 2 for r in result["results"])


def test_diagnostic_results_need_opt_in_and_keep_diagnostic_scope(tmp_path):
    root, config, request, a, b = paired_jobs(tmp_path, diagnostic=True)
    with pytest.raises(ValueError, match="diagnostic"):
        summarize_job(load_published_job(a))
    with pytest.raises(ValueError, match="diagnostic"):
        analyze_jobs(root, root / "results", config, [a, b], pairs=[(a, b)])
    report = analyze_jobs(
        root,
        root / "results",
        config,
        [a, b],
        pairs=[(a, b)],
        allow_diagnostic=True,
        n_resamples=257,
    )
    assert report["scope"] == "diagnostic" and report["resampling_unit"] == "example_id"
    assert len(report["jobs"]) == 2 and len(report["comparisons"]) == 1


@pytest.mark.parametrize(
    "change",
    [
        {"target": 0},
        {"ranking": "absolute"},
        {"mask_token": "other"},
        {"removals": ("delete",)},
        {"k_percents": (25, 50)},
    ],
)
def test_different_evaluation_conditions_cannot_be_compared(tmp_path, change):
    root, config, request, a, b = paired_jobs(tmp_path)
    changed = run(root, config, replace(request, **change))
    right = load_published_job(root / "results/experiments" / changed["experiment_id"])
    with pytest.raises(ValueError, match="condition|target|metric"):
        compare_jobs(load_published_job(a), right)


def test_other_checkpoint_is_not_silently_pooled_or_paired(tmp_path):
    root, config, request, a, b = paired_jobs(tmp_path)
    training = json.loads(request.training_manifest.read_text())
    training["seed"] = 43
    alternate = root / "seed43-proof.json"
    alternate.write_text(json.dumps(training))
    changed = run(root, config, replace(request, training_manifest=alternate))
    c = root / "results/experiments" / changed["experiment_id"]
    report = analyze_jobs(root, root / "results", config, [a, c], n_resamples=257)
    assert {job["training_seed"] for job in report["jobs"]} == {42, 43}
    assert all(row["n"] == 4 for job in report["jobs"] for row in job["statistics"])
    with pytest.raises(ValueError, match="checkpoint|training|condition"):
        compare_jobs(load_published_job(a), load_published_job(c))


@pytest.mark.parametrize(
    "artifact", ["summary.json", "examples.jsonl", "explanation_evaluation_run.json"]
)
def test_corrupt_published_artifacts_are_rejected(tmp_path, artifact):
    root, config, request, a, b = paired_jobs(tmp_path)
    (a / artifact).write_text("changed")
    with pytest.raises(ValueError):
        load_published_job(a)


def test_incomplete_job_and_duplicate_job_inputs_are_rejected(tmp_path):
    root, config, request, a, b = paired_jobs(tmp_path)
    (a / "explanation_evaluation_run.json").unlink()
    with pytest.raises(ValueError, match="complete|published|manifest"):
        load_published_job(a)
    with pytest.raises(ValueError, match="duplicate|Duplicate"):
        analyze_jobs(root, root / "results", config, [b, b])


def test_analysis_does_not_load_models_or_recompute_explanations(tmp_path, monkeypatch):
    import eval.explanation_runs as runner

    root, config, request, a, b = paired_jobs(tmp_path)
    monkeypatch.setattr(
        runner, "_load_model", lambda *a, **k: pytest.fail("Statistics must not load a model")
    )
    monkeypatch.setattr(
        runner, "_explain", lambda *a, **k: pytest.fail("Statistics must not explain inputs")
    )
    report = analyze_jobs(
        root, root / "results", config, [a, b], pairs=[(a, b)], seed=101, n_resamples=257
    )
    assert report["bootstrap_seed"] == 101
    assert report["multiplicity"] == "pointwise_unadjusted"
    assert all(row["n"] == 4 for job in report["jobs"] for row in job["statistics"])


def test_cli_reports_pairs_without_loading_a_model(tmp_path, monkeypatch):
    import scripts.analyze_explanations as cli

    root, config, request, a, b = paired_jobs(tmp_path)
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "load_config", lambda: config)
    report = cli.main(
        [
            "--job",
            str(a),
            "--job",
            str(b),
            "--pair",
            str(a),
            str(b),
            "--resamples",
            "257",
            "--seed",
            "99",
            "--results-dir",
            str(root / "results"),
        ]
    )
    assert report["bootstrap_seed"] == 99 and len(report["comparisons"]) == 1


@pytest.mark.parametrize("boundary", ["run", "publish"])
def test_changed_statistics_inputs_cannot_be_published(tmp_path, monkeypatch, boundary):
    import eval.explanation_statistics as module

    root, config, request, a, b = paired_jobs(tmp_path)
    if boundary == "run":
        original = module.ExperimentRun

        def changed_run(*args, **kwargs):
            (a / "summary.json").write_text("changed-after-read")
            return original(*args, **kwargs)

        monkeypatch.setattr(module, "ExperimentRun", changed_run)
    else:
        original = module._write_json

        def changed_write(path, payload):
            original(path, payload)
            if path.name == "statistics.json":
                (a / "summary.json").write_text("changed-before-publication")

        monkeypatch.setattr(module, "_write_json", changed_write)
    with pytest.raises(ValueError, match="input|changed|differ"):
        analyze_jobs(root, root / "results", config, [a, b])
    assert not list((root / "results/statistics").glob("*/statistics.json"))


def test_analysis_code_is_bound_before_resampling(tmp_path, monkeypatch):
    import eval.explanation_statistics as module

    root, config, request, a, b = paired_jobs(tmp_path)
    original = module.summarize_job
    changed = False

    def changing_code(*args, **kwargs):
        nonlocal changed
        result = original(*args, **kwargs)
        if not changed:
            path = root / "eval/bootstrap.py"
            path.write_text(path.read_text() + "\n# changed during resampling\n")
            changed = True
        return result

    monkeypatch.setattr(module, "summarize_job", changing_code)
    with pytest.raises(ValueError, match="implementation|changed|input"):
        analyze_jobs(root, root / "results", config, [a, b])


def test_analysis_publication_is_exclusively_locked(tmp_path):
    from eval.explanation_store import job_lock

    root, config, request, a, b = paired_jobs(tmp_path)
    first = analyze_jobs(root, root / "results", config, [a, b], n_resamples=257)
    directory = root / "results/statistics" / first["analysis_id"]
    with job_lock(directory), pytest.raises(RuntimeError, match="already running"):
        analyze_jobs(root, root / "results", config, [a, b], n_resamples=257)
    published = json.loads((directory / "statistics.json").read_text())
    assert published["run_id"] == first["run_id"]
