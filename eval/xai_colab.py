"""Input-bound Colab progress validation and explicit CUDA/pilot completion gates."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from common.experiments import ExperimentIdentity, ModelVariant
from eval.explanation_runs import _method_options
from eval.explanation_store import digest, load_examples
from eval.published_jobs import load_published_job
from eval.xai_plan import plan_jobs, request_for, task_key

GPU_FLAGS = (
    "cpu_cuda_probability",
    "native_embedding_forward",
    "gradient_finite",
    "ig_own_captum",
    "ig_cpu_cuda",
    "rollout_finite",
)
GPU_TESTS = {f"test_cuda_xai_methods[{d}]" for d in ("sst2", "snli", "polemo2", "cdsc_e")}
GPU_TESTS.add("test_real_cuda_cost_pilot_has_synchronized_positive_device_peaks")


def definition_task(root: Path, manifest: dict, definition: dict) -> dict:
    """Validate a progress definition against the packaged data, code and checkpoint.

    Args:
        root: Extracted project root.
        manifest: Verified immutable input.
        definition: Claimed experiment identity.

    Returns:
        Matching declared pilot or research task.

    Raises:
        ValueError: If identity or any shared evaluation setting differs.
    """
    d = definition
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
    if identity.to_dict() != d or d["phase"] != "xai":
        raise ValueError("Progress identity mismatch")
    dataset = manifest["dataset_id"]
    p = d["parameters"]
    pilot = bool(p.get("cost_pilot"))
    task = {
        "dataset_id": dataset,
        "training_seed": d["training_seed"],
        "method": d["method"],
        "method_seed": d["method_seed"],
        "split": "full" if pilot else p["scope"],
        "cost_pilot": pilot,
        "limit": 10 if pilot else None,
    }
    if task not in plan_jobs(dataset, "pilot" if pilot else "all"):
        raise ValueError("Progress task is outside the declared matrix")
    if (
        d["variant"]["dataset_id"] != dataset
        or d["protocol_id"] != manifest["protocol_id"]
        or p["implementation"] != manifest["implementation"]
        or not p["runtime"]["device"].startswith("cuda")
        or p["scope"] != ("diagnostic" if pilot else task["split"])
        or p["limit"] != task["limit"]
    ):
        raise ValueError("Progress source/device/scope differs from input protocol")
    run = next(r for r in manifest["checkpoints"] if r["seed"] == task["training_seed"])
    req = request_for(root, manifest, task)
    expected_metrics = {
        "k_percents": [1, 5, 10, 20, 50],
        "removals": ["delete", "mask"],
        "ranking": "signed",
        "mask_token": manifest["mask_token"],
        "batch_size": 8,
    }
    prefix = f"data/processed/{dataset}" if pilot else manifest["cohort_directory"]
    filenames = (
        ("summary.json", "val.parquet")
        if pilot
        else ("manifest.json", "test_explain.parquet", "test_explain_slow.parquet")
    )
    cohort = {n: manifest["files"][f"{prefix}/{n}"] for n in filenames}
    cohort_id = (
        f"{dataset}/val-cost-pilot/{digest(cohort)}"
        if pilot
        else f"{dataset}/{task['split']}/{cohort['manifest.json']['sha256']}"
    )
    if (
        d["checkpoint_sha256"] != run["checkpoint_sha256"]
        or p["training_run_id"] != run["run_id"]
        or p["training_manifest_sha256"] != manifest["files"][run["training_manifest"]]["sha256"]
        or p["method_options"] != _method_options(req, manifest["mask_token"])
        or p["metrics"] != expected_metrics
        or p["cohort_files"] != cohort
        or d["cohort_id"] != cohort_id
    ):
        raise ValueError("Progress checkpoint/data/parameters differ from packaged protocol")
    return task


def collect_progress(root: Path, manifest: dict) -> list[dict]:
    """Read only matching CUDA progress, verifying atomic examples and publications.

    Args:
        root: Project root.
        manifest: Verified input binding.

    Returns:
        Validated namespaces, tasks and optional complete published jobs.
    """
    found = []
    for path in sorted((root / "results/experiments").glob("*/progress/state.json")):
        state = json.loads(path.read_text())
        d = state["definition"]
        p = d["parameters"]
        if (
            d["variant"]["dataset_id"] != manifest["dataset_id"]
            or p.get("implementation") != manifest["implementation"]
            or not p["runtime"]["device"].startswith("cuda")
        ):
            continue
        task = definition_task(root, manifest, d)
        namespace = path.parent.parent
        if namespace.name != d["experiment_id"]:
            raise ValueError("Progress namespace identity mismatch")
        expected = state["expected"]
        n = 10 if task["cost_pilot"] else manifest["cohort_sizes"][task["split"]]
        if len(expected) != n or digest(expected) != d["parameters"]["selected_examples_sha256"]:
            raise ValueError("Progress expected cohort integrity/size mismatch")
        payloads = load_examples(path.parent, expected, d)
        published = None
        if (namespace / "explanation_evaluation_run.json").exists():
            published = load_published_job(namespace)
            if published.definition != d or published.summary["evaluated_n"] != n:
                raise ValueError("Published job differs from its progress")
        found.append(
            {
                "namespace": namespace,
                "definition": d,
                "task": task,
                "completed_n": len(payloads),
                "published": published,
            }
        )
    return found


def gpu_check(root: Path, manifest: dict) -> dict | None:
    """Verify a completed CUDA-check proof and its unskipped pytest XML evidence."""
    from scripts.package_colab_xai import control_directory, safe_path

    directory = control_directory(root, manifest)
    path = directory / "gpu_check.json"
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    if (
        value.get("status") != "passed"
        or value.get("input_id") != digest(manifest)
        or value.get("implementation") != manifest["implementation"]
        or not value.get("runtime", {}).get("device", "").startswith("cuda")
        or any(value.get("checks", {}).get(key) is not True for key in GPU_FLAGS)
    ):
        raise ValueError("Invalid CUDA check proof")
    xml = safe_path(root, value["cuda_tests"]["path"])
    if (
        not xml.is_relative_to(directory)
        or hashlib.sha256(xml.read_bytes()).hexdigest() != value["cuda_tests"]["sha256"]
    ):
        raise ValueError("CUDA test evidence hash/path mismatch")
    tests = ET.fromstring(xml.read_bytes()).findall(".//testcase")
    if not GPU_TESTS <= {t.get("name") for t in tests} or any(
        t.find(tag) is not None for t in tests for tag in ("failure", "error", "skipped")
    ):
        raise ValueError("CUDA tests must pass without failures or skips")
    return value


def completion_state(root: Path, manifest: dict, progress: list[dict] | None = None) -> dict:
    """Count current-context published tasks; never combine runtime versions or GPU types."""
    items = collect_progress(root, manifest) if progress is None else progress
    check = gpu_check(root, manifest)
    runtime = check["runtime"] if check else None
    pilot = set()
    research = set()
    for item in items:
        if item["published"] is None or item["definition"]["parameters"]["runtime"] != runtime:
            continue
        target = pilot if item["task"]["cost_pilot"] else research
        target.add(task_key(item["task"]))
    expected_pilot = {task_key(t) for t in plan_jobs(manifest["dataset_id"], "pilot")}
    expected_research = {task_key(t) for t in plan_jobs(manifest["dataset_id"], "all")}
    return {
        "runtime": runtime,
        "cuda_check_passed": check is not None,
        "pilot_complete": pilot == expected_pilot,
        "completed_pilot_jobs": len(pilot),
        "completed_research_jobs": len(research),
        "expected_research_jobs": 39,
        "complete": check is not None and pilot == expected_pilot and research == expected_research,
    }
