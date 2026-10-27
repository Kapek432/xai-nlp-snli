"""Partial Colab exports preserve atomic progress and never restore foreign code."""

import json

import pytest

from tests.test_colab_xai_bundle import xai_project


def test_empty_partial_export_restores_only_input_bound_control_state(tmp_path):
    from common.archives import extract_verified, verified_archive
    from scripts.package_colab_xai import (
        INPUT_MANIFEST,
        OUTPUT_MANIFEST,
        build_bundle,
        control_directory,
        export_results,
        restore_results,
    )

    root = xai_project(tmp_path)
    input_zip = tmp_path / "input.zip"
    manifest = build_bundle(root, input_zip, "sst2")
    (root / INPUT_MANIFEST).write_text(json.dumps(manifest))
    control = control_directory(root, manifest)
    control.mkdir(parents=True)
    (control / "note.json").write_text('{"phase":"before_gpu_check"}')
    output = tmp_path / "progress.zip"
    exported = export_results(root, output, allow_partial=True)
    assert not exported["complete"] and exported["completed_research_jobs"] == 0
    with verified_archive(output, OUTPUT_MANIFEST) as (z, m):
        assert not any(n.endswith("model.safetensors") for n in z.namelist())
        assert not any(n.startswith(("common/", "scripts/")) for n in z.namelist())
    fresh = tmp_path / "fresh"
    extract_verified(input_zip, INPUT_MANIFEST, fresh)
    restore_results(fresh, output)
    assert (
        control_directory(fresh, manifest) / "note.json"
    ).read_text() == '{"phase":"before_gpu_check"}'
    assert (fresh / "common/tasks.py").read_bytes() == (root / "common/tasks.py").read_bytes()
    with pytest.raises(ValueError, match="complete|39|unfinished"):
        export_results(fresh, tmp_path / "full.zip", allow_partial=False)


def test_restore_rejects_different_input_and_unexpected_file(tmp_path):
    from common.archives import write_archive
    from eval.explanation_store import digest
    from scripts.package_colab_xai import (
        INPUT_MANIFEST,
        OUTPUT_MANIFEST,
        build_bundle,
        restore_results,
    )

    root = xai_project(tmp_path)
    m = build_bundle(root, tmp_path / "in.zip", "sst2")
    (root / INPUT_MANIFEST).write_text(json.dumps(m))
    (root / "evil.py").write_text("not executed")
    output = tmp_path / "evil.zip"
    write_archive(
        root,
        output,
        [root / INPUT_MANIFEST, root / "evil.py"],
        OUTPUT_MANIFEST,
        {
            "kind": "xai_evaluation_output",
            "dataset_id": "sst2",
            "input_id": digest(m),
            "job_ids": [],
            "complete": False,
        },
    )
    with pytest.raises(ValueError, match="path|restore|Unexpected"):
        restore_results(root, output)
    foreign = tmp_path / "foreign.zip"
    write_archive(
        root,
        foreign,
        [root / INPUT_MANIFEST],
        OUTPUT_MANIFEST,
        {
            "kind": "xai_evaluation_output",
            "dataset_id": "sst2",
            "input_id": "foreign",
            "job_ids": [],
            "complete": False,
        },
    )
    with pytest.raises(ValueError, match="input|bundle"):
        restore_results(root, foreign)


def cuda_partial_fixture(root, m):
    # Serialized CUDA progress fixture derived from a real CPU job. It is not
    # evidence of CUDA execution and cannot pass the production CUDA/pilot gate.
    from copy import deepcopy

    import torch

    from common.config import load_config
    from common.experiments import ExperimentIdentity, ModelVariant
    from eval.explanation_runs import run_explanations
    from eval.explanation_store import save_example
    from eval.xai_plan import plan_jobs, request_for

    task = plan_jobs("sst2", "fast")[0]
    summary = run_explanations(
        root,
        root / "results",
        load_config(),
        request_for(root, m, task),
        device=torch.device("cpu"),
    )
    old = root / "results/experiments" / summary["experiment_id"]
    state = json.loads((old / "progress/state.json").read_text())
    d = deepcopy(state["definition"])
    d["parameters"]["runtime"]["device"] = "cuda"
    d["parameters"]["runtime"]["device_name"] = "unit-fixture"
    identity = ExperimentIdentity(
        d["protocol_id"],
        ModelVariant(**d["variant"]),
        d["training_seed"],
        d["phase"],
        d["method"],
        d["method_seed"],
        d["cohort_id"],
        d["checkpoint_sha256"],
        parameters=d["parameters"],
    )
    definition = identity.to_dict()
    namespace = root / "results/experiments" / definition["experiment_id"]
    progress = namespace / "progress"
    (progress / "examples").mkdir(parents=True)
    state["definition"] = definition
    (progress / "state.json").write_text(json.dumps(state))
    payload = json.loads((old / "examples.jsonl").read_text().splitlines()[0])
    payload["experiment_id"] = definition["experiment_id"]
    for record in payload["records"]:
        record["experiment_id"] = definition["experiment_id"]
    save_example(progress, payload, state["expected"][0], definition)
    return namespace


def test_partial_archive_round_trip_keeps_completed_example_bytes(tmp_path):
    from common.archives import extract_verified
    from scripts.package_colab_xai import (
        INPUT_MANIFEST,
        build_bundle,
        export_results,
        restore_results,
    )

    root = xai_project(tmp_path)
    input_zip = tmp_path / "input.zip"
    m = build_bundle(root, input_zip, "sst2")
    (root / INPUT_MANIFEST).write_text(json.dumps(m))
    namespace = cuda_partial_fixture(root, m)
    example = next((namespace / "progress/examples").glob("*.json"))
    output = tmp_path / "partial.zip"
    result = export_results(root, output, allow_partial=True)
    assert not result["complete"] and result["job_ids"] == [namespace.name]
    fresh = tmp_path / "fresh"
    extract_verified(input_zip, INPUT_MANIFEST, fresh)
    restore_results(fresh, output)
    restored = fresh / example.relative_to(root)
    assert restored.read_bytes() == example.read_bytes()


def test_invalid_progress_payload_is_rejected_before_promoting_any_files(tmp_path):
    from common.archives import extract_verified, write_archive
    from scripts.package_colab_xai import (
        INPUT_MANIFEST,
        OUTPUT_MANIFEST,
        build_bundle,
        export_results,
        restore_results,
    )

    root = xai_project(tmp_path)
    input_zip = tmp_path / "input.zip"
    m = build_bundle(root, input_zip, "sst2")
    (root / INPUT_MANIFEST).write_text(json.dumps(m))
    namespace = cuda_partial_fixture(root, m)
    output = tmp_path / "valid.zip"
    export_results(root, output, allow_partial=True)
    staging = tmp_path / "staging"
    meta = extract_verified(output, OUTPUT_MANIFEST, staging)
    example = next((staging / namespace.relative_to(root) / "progress/examples").glob("*.json"))
    value = json.loads(example.read_text())
    value["payload"]["label"] = 9
    example.write_text(json.dumps(value))  # intentionally stale per-example checksum
    corrupt = tmp_path / "corrupt.zip"
    write_archive(
        staging,
        corrupt,
        [staging / n for n in meta["files"]],
        OUTPUT_MANIFEST,
        {k: v for k, v in meta.items() if k not in {"files", "schema_version"}},
    )
    fresh = tmp_path / "fresh"
    extract_verified(input_zip, INPUT_MANIFEST, fresh)
    with pytest.raises(ValueError, match="SHA|integrity"):
        restore_results(fresh, corrupt)
    assert not (fresh / namespace.relative_to(root)).exists()


def test_repeated_derived_export_can_replace_only_matching_output_archives(tmp_path):
    from scripts.package_colab_xai import INPUT_MANIFEST, build_bundle, export_results

    root = xai_project(tmp_path)
    input_zip = tmp_path / "input.zip"
    m = build_bundle(root, input_zip, "sst2")
    (root / INPUT_MANIFEST).write_text(json.dumps(m))
    output = tmp_path / "progress.zip"
    first = export_results(root, output, allow_partial=True)
    again = export_results(root, output, allow_partial=True, replace_output=True)
    assert first == again
    before = input_zip.read_bytes()
    with pytest.raises(ValueError):
        export_results(root, input_zip, allow_partial=True, replace_output=True)
    assert input_zip.read_bytes() == before


def test_export_rejects_changed_unfinished_expected_example(tmp_path):
    from scripts.package_colab_xai import INPUT_MANIFEST, build_bundle, export_results

    root = xai_project(tmp_path)
    m = build_bundle(root, tmp_path / "input.zip", "sst2")
    (root / INPUT_MANIFEST).write_text(json.dumps(m))
    namespace = cuda_partial_fixture(root, m)
    state_path = namespace / "progress/state.json"
    state = json.loads(state_path.read_text())
    state["expected"][1]["input_sha256"] = "0" * 64  # an example not yet computed
    state_path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="expected|integrity|cohort"):
        export_results(root, tmp_path / "bad-state.zip", allow_partial=True)


def test_restore_rejects_changed_expected_digest_before_writing_project(tmp_path):
    from common.archives import extract_verified, write_archive
    from scripts.package_colab_xai import (
        INPUT_MANIFEST,
        OUTPUT_MANIFEST,
        build_bundle,
        export_results,
        restore_results,
    )

    root = xai_project(tmp_path)
    input_zip = tmp_path / "input.zip"
    m = build_bundle(root, input_zip, "sst2")
    (root / INPUT_MANIFEST).write_text(json.dumps(m))
    namespace = cuda_partial_fixture(root, m)
    output = tmp_path / "valid.zip"
    export_results(root, output, allow_partial=True)
    staging = tmp_path / "stage"
    meta = extract_verified(output, OUTPUT_MANIFEST, staging)
    state_path = staging / namespace.relative_to(root) / "progress/state.json"
    state = json.loads(state_path.read_text())
    state["expected"][1]["input_sha256"] = "0" * 64
    state_path.write_text(json.dumps(state))
    bad = tmp_path / "changed.zip"
    write_archive(
        staging,
        bad,
        [staging / n for n in meta["files"]],
        OUTPUT_MANIFEST,
        {k: v for k, v in meta.items() if k not in {"files", "schema_version"}},
    )
    fresh = tmp_path / "fresh"
    extract_verified(input_zip, INPUT_MANIFEST, fresh)
    with pytest.raises(ValueError, match="expected|integrity|cohort"):
        restore_results(fresh, bad)
    assert not (fresh / namespace.relative_to(root)).exists()
