"""Checkpoint-bound jobs preserve complete examples across interruptions and transfers."""

import json
import shutil
from dataclasses import replace

import pytest
import torch

from common.config import PROJECT_ROOT, load_config
from common.runs import fingerprint_files
from data_io.explain_subsets import prepare_explain_subsets
from eval.explanation_runs import EvaluationRequest, run_explanations
from tests.test_explain_subsets import make_source
from tests.test_gradient_adapter import wrapper_for
from tests.test_transformer import tiny_wrapper


def project(tmp_path, *, transformer=False):
    root = tmp_path / "project"
    root.mkdir()
    for folder in ("common", "data_io", "neural", "explain", "eval", "scripts", "baselines"):
        shutil.copytree(
            PROJECT_ROOT / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__")
        )
    config = load_config()
    (root / "configs").mkdir()
    shutil.copy2(PROJECT_ROOT / "configs/config.yaml", root / "configs/config.yaml")
    source = make_source(root)
    cohort = prepare_explain_subsets(
        source, "sst2", root / "cohorts/full_v1", full_size=4, slow_size=2
    )
    model = tiny_wrapper() if transformer else wrapper_for(max_len=12)
    model.run_id = "tiny-training"
    if transformer:
        model.checkpoint_role = "fine_tuned"
    checkpoint = root / ("checkpoint" if transformer else "checkpoint.pt")
    model.save(checkpoint)
    files = [p for p in checkpoint.rglob("*") if p.is_file()] if transformer else [checkpoint]
    manifest = {
        "status": "completed",
        "kind": "transformer_train" if transformer else "bilstm_train",
        "run_id": "tiny-training",
        "seed": 42,
        "outputs": fingerprint_files(files, root),
    }
    training = root / "training.json"
    training.write_text(json.dumps(manifest))
    request = EvaluationRequest(
        dataset_id="sst2",
        family="distilbert" if transformer else "bilstm",
        checkpoint=checkpoint,
        training_manifest=training,
        cohort_directory=cohort,
        method="random",
        method_seed=101,
        k_percents=(0, 50, 100),
        removals=("delete", "mask"),
    )
    return root, config, request


def run(root, config, request, **kwargs):
    return run_explanations(
        root, root / "results", config, request, device=torch.device("cpu"), **kwargs
    )


def test_real_job_publishes_ordered_examples_and_complete_checkpoint_context(tmp_path):
    root, config, request = project(tmp_path)
    summary = run(root, config, request)
    assert summary["complete"] is True and summary["evaluated_n"] == summary["cohort_n"] == 4
    assert summary["scope"] == "full" and summary["training_seed"] == 42
    namespace = root / "results/experiments" / summary["experiment_id"]
    rows = [json.loads(line) for line in (namespace / "examples.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and len({row["example_id"] for row in rows}) == 4
    assert [row["example_index"] for row in rows] == list(range(4))
    assert all(len(row["records"]) == 6 for row in rows)
    assert all(row["checkpoint_sha256"] == summary["checkpoint_sha256"] for row in rows)
    assert all(r["example_id"] == row["example_id"] for row in rows for r in row["records"])


def test_interruption_and_resume_reuse_completed_examples_and_completed_job(tmp_path, monkeypatch):
    import eval.explanation_runs as module

    root, config, request = project(tmp_path)
    original = module._explain
    calls = []

    def interrupted(model, item, **options):
        calls.append(item)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return original(model, item, **options)

    monkeypatch.setattr(module, "_explain", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(root, config, request)
    completed = list((root / "results/experiments").glob("*/progress/examples/*.json"))
    assert len(completed) == 1
    before = completed[0].read_bytes()
    called_after = []

    def resumed(model, item, **options):
        called_after.append(item)
        return original(model, item, **options)

    monkeypatch.setattr(module, "_explain", resumed)
    summary = run(root, config, request)
    assert len(called_after) == 3 and calls[0] not in called_after
    assert completed[0].read_bytes() == before
    monkeypatch.setattr(
        module, "_load_model", lambda *a, **k: pytest.fail("Complete job cannot reload model")
    )
    cached = run(root, config, request)
    assert cached["run_id"] == summary["run_id"]
    assert len(called_after) == 3


def test_corrupt_cached_example_is_rejected_before_recomputation(tmp_path, monkeypatch):
    import eval.explanation_runs as module

    root, config, request = project(tmp_path)
    run(root, config, request)
    path = next((root / "results/experiments").glob("*/progress/examples/*.json"))
    payload = json.loads(path.read_text())
    payload["payload"]["label"] = 9
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(
        module, "_load_model", lambda *a, **k: pytest.fail("Corrupt cache cannot load a model")
    )
    with pytest.raises(ValueError, match="hash|SHA|integrity"):
        run(root, config, request)


@pytest.mark.parametrize(
    "change",
    [
        {"method_seed": 102},
        {"k_percents": (25, 50)},
        {"removals": ("delete",)},
        {"ranking": "absolute"},
        {"mask_token": "other-marker"},
        {"cohort_split": "slow"},
        {"diagnostic": True, "limit": 2},
        {"target": 0},
    ],
)
def test_changed_axes_get_distinct_result_namespaces(tmp_path, change):
    root, config, request = project(tmp_path)
    first = run(root, config, request)
    second = run(root, config, replace(request, **change))
    assert first["experiment_id"] != second["experiment_id"]
    assert first["run_id"] != second["run_id"]


@pytest.mark.parametrize(
    "request_changes",
    [
        {"method_seed": None},
        {"method_seed": 42},
        {"method": "ig"},
        {"limit": 2},
        {"limit": 0, "diagnostic": True},
        {"removals": ("pad",)},
        {"k_percents": (50, 50)},
        {"family": "herbert"},
    ],
)
def test_unsupported_or_ambiguous_protocol_is_rejected(tmp_path, request_changes):
    root, config, request = project(tmp_path)
    with pytest.raises(ValueError):
        run(root, config, replace(request, **request_changes))


def test_checkpoint_changes_require_matching_training_proof(tmp_path):
    root, config, request = project(tmp_path)
    request.checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint|SHA|training"):
        run(root, config, request)


def test_checkpoint_run_must_match_training_manifest(tmp_path):
    root, config, request = project(tmp_path)
    manifest = json.loads(request.training_manifest.read_text())
    manifest["run_id"] = "different-training"
    request.training_manifest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="run"):
        run(root, config, request)


def test_no_resume_refuses_existing_progress(tmp_path):
    root, config, request = project(tmp_path)
    run(root, config, request)
    with pytest.raises(FileExistsError):
        run(root, config, request, resume=False)


@pytest.mark.parametrize("method", ["random", "occlusion", "ig", "grad_x_input", "lime"])
def test_native_transformer_checkpoint_can_be_evaluated(tmp_path, method):
    root, config, request = project(tmp_path, transformer=True)
    request = replace(
        request,
        method=method,
        method_seed=101 if method in {"random", "lime"} else None,
        ig_steps=2,
        ig_backend="own",
        lime_samples=16,
        diagnostic=True,
        limit=1,
    )
    summary = run(root, config, request)
    assert summary["evaluated_n"] == 1 and summary["scope"] == "diagnostic"
    assert summary["cohort_complete"] is False


def test_completed_project_can_be_moved_and_resumed(tmp_path):
    root, config, request = project(tmp_path)
    summary = run(root, config, request)
    moved = tmp_path / "moved"
    shutil.copytree(root, moved)
    request = replace(
        request,
        checkpoint=moved / request.checkpoint.relative_to(root),
        training_manifest=moved / request.training_manifest.relative_to(root),
        cohort_directory=moved / request.cohort_directory.relative_to(root),
    )
    resumed = run(moved, config, request)
    assert resumed["experiment_id"] == summary["experiment_id"]
    assert resumed["run_id"] == summary["run_id"]


def test_progress_count_is_rebuilt_from_committed_examples_on_resume(tmp_path):
    root, config, request = project(tmp_path)
    first = run(root, config, request)
    status = root / "results/experiments" / first["experiment_id"] / "progress/status.json"
    status.write_text(json.dumps({"completed_n": 0, "complete": False}))
    resumed = run(root, config, request)
    assert resumed["run_id"] == first["run_id"]
    assert json.loads(status.read_text())["completed_n"] == 4


def test_native_checkpoint_files_must_share_one_training_output_prefix(tmp_path):
    root, config, request = project(tmp_path, transformer=True)
    manifest = json.loads(request.training_manifest.read_text())
    manifest["outputs"] = {
        f"different-{i}/" + key.split("/", 1)[1]: value
        for i, (key, value) in enumerate(manifest["outputs"].items())
    }
    request.training_manifest.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checkpoint|Checkpoint|training"):
        run(root, config, request)


def test_concurrent_writer_is_rejected(tmp_path):
    from eval.explanation_store import job_lock

    root, config, request = project(tmp_path)
    summary = run(root, config, request)
    namespace = root / "results/experiments" / summary["experiment_id"]
    with job_lock(namespace), pytest.raises(RuntimeError, match="already running"):
        run(root, config, request)


def test_corrupt_published_output_is_not_used_as_a_completed_cache(tmp_path):
    root, config, request = project(tmp_path)
    summary = run(root, config, request)
    namespace = root / "results/experiments" / summary["experiment_id"]
    (namespace / "examples.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="history|Published|differ"):
        run(root, config, request)


def test_other_cohort_version_and_checkpoint_cannot_share_cache(tmp_path):
    root, config, request = project(tmp_path)
    first = run(root, config, request)
    cohort = prepare_explain_subsets(
        root / "source/sst2", "sst2", root / "cohorts/other", full_size=4, slow_size=2, seed=43
    )
    second = run(root, config, replace(request, cohort_directory=cohort))
    model = wrapper_for(max_len=12)
    model.run_id = "other-training"
    with torch.no_grad():
        model.model.classifier.weight.add_(0.1)
    checkpoint = root / "other.pt"
    model.save(checkpoint)
    manifest = root / "other-training.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "completed",
                "kind": "bilstm_train",
                "run_id": model.run_id,
                "seed": 42,
                "outputs": fingerprint_files([checkpoint], root),
            }
        )
    )
    third = run(root, config, replace(request, checkpoint=checkpoint, training_manifest=manifest))
    assert len({r["experiment_id"] for r in [first, second, third]}) == 3


def test_ig_parameters_are_bound_to_the_experiment(tmp_path):
    root, config, request = project(tmp_path)
    request = replace(
        request,
        method="ig",
        method_seed=None,
        ig_steps=2,
        ig_backend="own",
        diagnostic=True,
        limit=1,
    )
    first = run(root, config, request)
    second = run(root, config, replace(request, ig_steps=3))
    third = run(root, config, replace(request, aggregation="mean"))
    assert len({r["experiment_id"] for r in [first, second, third]}) == 3


@pytest.mark.parametrize("method", ["random", "grad_x_input", "lime"])
def test_cli_runs_explicit_diagnostic_scope(tmp_path, monkeypatch, method):
    import scripts.evaluate_explanations as cli

    root, config, request = project(tmp_path)
    monkeypatch.setattr(cli, "ROOT", root)
    summary = cli.main(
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
            method,
            *(["--method-seed", "101"] if method != "grad_x_input" else []),
            "--lime-samples",
            "16",
            "--diagnostic",
            "--limit",
            "1",
            "--results-dir",
            str(root / "results"),
        ]
    )
    assert summary["scope"] == "diagnostic" and summary["evaluated_n"] == 1
    assert summary["cohort_complete"] is False


def test_interrupted_final_publication_can_resume_without_reexplaining(tmp_path, monkeypatch):
    import eval.explanation_runs as module

    root, config, request = project(tmp_path)
    original = run(root, config, request)
    namespace = root / "results/experiments" / original["experiment_id"]
    (namespace / "explanation_evaluation_run.json").unlink()
    monkeypatch.setattr(
        module,
        "_load_model",
        lambda *a, **k: pytest.fail("Committed examples must survive publication interruption"),
    )
    resumed = run(root, config, request)
    assert resumed["complete"] is True and resumed["evaluated_n"] == 4
    assert resumed["run_id"] != original["run_id"]


def test_missing_committed_artifact_is_an_integrity_error(tmp_path):
    root, config, request = project(tmp_path)
    summary = run(root, config, request)
    namespace = root / "results/experiments" / summary["experiment_id"]
    (namespace / "summary.json").unlink()
    with pytest.raises(ValueError, match="missing|integrity"):
        run(root, config, request)


@pytest.mark.parametrize("input_kind", ["checkpoint", "proof", "cohort"])
@pytest.mark.parametrize("boundary", ["lock", "run"])
def test_inputs_changed_after_identity_cannot_be_calculated_or_cached(
    tmp_path, monkeypatch, input_kind, boundary
):
    from contextlib import contextmanager

    import eval.explanation_runs as module

    root, config, request = project(tmp_path)

    def mutate():
        if input_kind == "checkpoint":
            model = wrapper_for(max_len=12)
            model.run_id = "tiny-training"
            with torch.no_grad():
                model.model.classifier.weight.add_(0.1)
            model.save(request.checkpoint)
        elif input_kind == "proof":
            manifest = json.loads(request.training_manifest.read_text())
            manifest["seed"] = 43
            request.training_manifest.write_text(json.dumps(manifest))
        else:
            path = request.cohort_directory / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["source_revision"] = "changed-after-identity"
            path.write_text(json.dumps(manifest))

    if boundary == "lock":
        original_lock = module.job_lock

        @contextmanager
        def changing_lock(namespace):
            with original_lock(namespace):
                mutate()
                yield

        monkeypatch.setattr(module, "job_lock", changing_lock)
    else:
        original_run = module.ExperimentRun

        def changing_run(*args, **kwargs):
            mutate()
            return original_run(*args, **kwargs)

        monkeypatch.setattr(module, "ExperimentRun", changing_run)
    monkeypatch.setattr(
        module,
        "_load_model",
        lambda *a, **k: pytest.fail("Changed bound inputs cannot load a model"),
    )
    with pytest.raises(ValueError, match="input|identity|changed"):
        run(root, config, request)
    assert not list((root / "results/experiments").glob("*/progress/examples/*.json"))


@pytest.mark.parametrize("boundary", ["lock", "load", "cache", "publish"])
def test_new_native_checkpoint_file_cannot_bypass_bound_inventory(tmp_path, monkeypatch, boundary):
    from contextlib import contextmanager

    import eval.explanation_runs as module

    root, config, request = project(tmp_path, transformer=True)

    def add_file():
        (request.checkpoint / "unrecorded.safetensors").write_bytes(b"new unbound model bytes")

    if boundary == "cache":
        run(root, config, request)
        original_completed = module._completed

        def changed_cache(*args):
            result = original_completed(*args)
            add_file()
            return result

        monkeypatch.setattr(module, "_completed", changed_cache)
    elif boundary == "lock":
        original_lock = module.job_lock

        @contextmanager
        def changed_lock(namespace):
            with original_lock(namespace):
                add_file()
                yield

        monkeypatch.setattr(module, "job_lock", changed_lock)
        monkeypatch.setattr(
            module, "_load_model", lambda *a, **k: pytest.fail("Unbound directory cannot be loaded")
        )
    elif boundary == "load":
        original_load = module._load_model

        def changed_load(*args):
            result = original_load(*args)
            add_file()
            return result

        monkeypatch.setattr(module, "_load_model", changed_load)
        monkeypatch.setattr(
            module, "_explain", lambda *a, **k: pytest.fail("Unbound directory cannot be explained")
        )
    else:
        original_save = module.save_example

        def changed_save(*args):
            original_save(*args)
            if args[2]["example_index"] == 3:
                add_file()

        monkeypatch.setattr(module, "save_example", changed_save)
    with pytest.raises(ValueError, match="[Cc]heckpoint|input|inventory"):
        run(root, config, request)


@pytest.mark.parametrize("method", ["grad_x_input", "lime"])
def test_new_explainers_run_resume_and_bind_their_options(tmp_path, method):
    root, config, request = project(tmp_path)
    request = replace(
        request,
        method=method,
        method_seed=101 if method == "lime" else None,
        diagnostic=True,
        limit=1,
        lime_samples=16,
    )
    first = run(root, config, request)
    cached = run(root, config, request)
    assert cached["run_id"] == first["run_id"]
    changed = (
        replace(request, lime_ridge_alpha=2)
        if method == "lime"
        else replace(request, grad_score="probability")
    )
    second = run(root, config, changed)
    assert first["experiment_id"] != second["experiment_id"]
    namespace = root / "results/experiments" / first["experiment_id"]
    row = json.loads((namespace / "examples.jsonl").read_text())
    assert row["explanation"]["method"] == method


def test_lime_requires_a_protocol_seed_and_binds_perturbation_and_budget(tmp_path):
    root, config, request = project(tmp_path)
    request = replace(request, method="lime", method_seed=None, diagnostic=True, limit=1)
    with pytest.raises(ValueError, match="seed"):
        run(root, config, request)
    request = replace(request, method_seed=101, lime_samples=16)
    first = run(root, config, request)
    changed = run(root, config, replace(request, lime_samples=32, lime_mode="mask"))
    assert first["experiment_id"] != changed["experiment_id"]


def test_lime_library_version_is_part_of_cache_identity(tmp_path, monkeypatch):
    import eval.explanation_runs as module

    root, config, request = project(tmp_path)
    request = replace(request, method="lime", lime_samples=16, diagnostic=True, limit=1)
    first = run(root, config, request)
    original_version = module.importlib.metadata.version
    monkeypatch.setattr(
        module.importlib.metadata,
        "version",
        lambda name: original_version(name) + ".test" if name == "lime" else original_version(name),
    )
    second = run(root, config, request)
    assert first["experiment_id"] != second["experiment_id"]


@pytest.mark.parametrize("method", ["lime", "occlusion"])
def test_method_specific_mask_does_not_leak_into_delete_only_metric_protocol(tmp_path, method):
    from eval.explanation_statistics import compare_jobs
    from eval.published_jobs import load_published_job

    root, config, request = project(tmp_path)
    request = replace(
        request,
        method=method,
        method_seed=101 if method == "lime" else None,
        diagnostic=True,
        limit=2,
        removals=("delete",),
        lime_mode="mask",
        occlusion_mode="mask",
        lime_samples=16,
    )
    first = run(root, config, request)
    second = run(root, config, replace(request, method="grad_x_input", method_seed=None))
    base = root / "results/experiments"
    left = load_published_job(base / first["experiment_id"])
    right = load_published_job(base / second["experiment_id"])
    assert left.definition["parameters"]["method_options"]["mask_token"] == "<unk>"
    assert left.definition["parameters"]["metrics"] == right.definition["parameters"]["metrics"]
    compared = compare_jobs(left, right, allow_diagnostic=True, n_resamples=128)
    assert all(row["paired_n"] == 2 for row in compared["results"])


@pytest.mark.parametrize("method", ["shap", "attention_rollout"])
def test_shap_rollout_runner_resume_and_method_parameter_identity(tmp_path, method):
    root, config, request = project(tmp_path, transformer=method == "attention_rollout")
    request = replace(
        request,
        method=method,
        method_seed=101 if method == "shap" else None,
        diagnostic=True,
        limit=2,
    )
    first = run(root, config, request)
    cached = run(root, config, request)
    assert cached["run_id"] == first["run_id"]
    changed = (
        replace(request, shap_max_evals=400)
        if method == "shap"
        else replace(request, aggregation="mean")
    )
    second = run(root, config, changed)
    assert first["experiment_id"] != second["experiment_id"]
    namespace = root / "results/experiments" / first["experiment_id"]
    rows = [json.loads(line) for line in (namespace / "examples.jsonl").read_text().splitlines()]
    assert all(r["explanation"]["method"] == method for r in rows)


def test_shap_protocol_seed_budget_and_mask_identity(tmp_path):
    root, config, request = project(tmp_path)
    request = replace(request, method="shap", diagnostic=True, limit=1)
    first = run(root, config, request)
    for options in ({"method_seed": None}, {"shap_max_evals": 0}, {"shap_mode": "pad"}):
        with pytest.raises(ValueError):
            run(root, config, replace(request, **options))
    with pytest.raises(ValueError, match="minimum"):
        run(root, config, replace(request, shap_max_evals=1))
    second = run(root, config, replace(request, shap_mode="mask"))
    assert first["experiment_id"] != second["experiment_id"]


def test_rollout_rejects_bilstm_and_method_seed_before_loading(tmp_path, monkeypatch):
    import eval.explanation_runs as module

    root, config, request = project(tmp_path)
    monkeypatch.setattr(module, "_load_model", lambda *a: pytest.fail("Must reject before loading"))
    with pytest.raises(ValueError, match="transformer|Rollout"):
        run(root, config, replace(request, method="attention_rollout", method_seed=None))
    with pytest.raises(ValueError, match="seed"):
        run(root, config, replace(request, method="attention_rollout", family="distilbert"))


def test_shap_version_is_bound_to_cache_identity(tmp_path, monkeypatch):
    import eval.explanation_runs as module

    root, config, request = project(tmp_path)
    request = replace(request, method="shap", diagnostic=True, limit=1)
    first = run(root, config, request)
    version = module.importlib.metadata.version
    monkeypatch.setattr(
        module.importlib.metadata,
        "version",
        lambda name: version(name) + ".test" if name == "shap" else version(name),
    )
    second = run(root, config, request)
    assert first["experiment_id"] != second["experiment_id"]


@pytest.mark.parametrize("method", ["shap", "attention_rollout"])
def test_cli_shap_rollout_executes_actual_job(tmp_path, monkeypatch, method):
    import scripts.evaluate_explanations as cli

    root, config, request = project(tmp_path, transformer=method == "attention_rollout")
    monkeypatch.setattr(cli, "ROOT", root)
    monkeypatch.setattr(cli, "load_config", lambda: config)
    options = [
        "--dataset",
        "sst2",
        "--family",
        request.family,
        "--checkpoint",
        str(request.checkpoint),
        "--training-manifest",
        str(request.training_manifest),
        "--cohort",
        str(request.cohort_directory),
        "--method",
        method,
        "--diagnostic",
        "--limit",
        "1",
        "--results-dir",
        str(root / "results"),
    ]
    if method == "shap":
        options += ["--method-seed", "101", "--shap-max-evals", "32", "--shap-mode", "mask"]
    summary = cli.main(options)
    assert summary["evaluated_n"] == 1 and summary["complete"]


def test_shap_mask_marker_does_not_leak_into_delete_only_metrics(tmp_path):
    from eval.explanation_statistics import compare_jobs
    from eval.published_jobs import load_published_job

    root, config, request = project(tmp_path)
    request = replace(
        request, method="shap", diagnostic=True, limit=2, shap_mode="mask", removals=("delete",)
    )
    first = run(root, config, request)
    second = run(root, config, replace(request, method="grad_x_input", method_seed=None))
    base = root / "results/experiments"
    left = load_published_job(base / first["experiment_id"])
    right = load_published_job(base / second["experiment_id"])
    assert left.definition["parameters"]["method_options"]["mask_token"] == "<unk>"
    assert left.definition["parameters"]["metrics"] == right.definition["parameters"]["metrics"]
    compared = compare_jobs(left, right, allow_diagnostic=True, n_resamples=128)
    assert all(row["paired_n"] == 2 for row in compared["results"])
