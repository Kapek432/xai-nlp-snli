"""Run input-bound CUDA checks, GPU cost pilot and resumable Transformer XAI phases."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.runs import _write_json
from common.tasks import get_dataset
from eval.cost_pilot import select_length_pilot, synchronize_device
from eval.explanation_runs import _runtime_context
from eval.explanation_store import digest
from eval.xai_colab import GPU_FLAGS, collect_progress, completion_state, gpu_check
from eval.xai_plan import plan_jobs, request_for, task_key
from neural.transformer import TransformerPredictProba
from scripts.package_colab_xai import control_directory, load_input


def require_ready(root: Path, manifest: dict, runtime: dict, phase: str) -> dict:
    """Require matching passed CUDA evidence, then a complete GPU pilot before research."""
    check = gpu_check(root, manifest)
    if check is None:
        raise ValueError("Run and pass the CUDA check before evaluating XAI")
    if check["runtime"] != runtime:
        raise ValueError("CUDA runtime/environment changed; rerun checks and pilot")
    status = completion_state(root, manifest)
    if phase != "pilot" and not status["pilot_complete"]:
        raise ValueError("Complete all seven matched GPU pilot jobs before research evaluation")
    return status


def check_cuda(root: Path, manifest: dict) -> dict:
    """Execute real CUDA tests and verify this dataset's own seed42 checkpoint.

    Args:
        root: Extracted project.
        manifest: Verified input with three own checkpoints.

    Returns:
        Passed proof only after CPU/CUDA probabilities, gradients, IG and rollout agree.

    Raises:
        RuntimeError: If CUDA is unavailable or numerical checks fail.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("Real CUDA is required; no CPU fallback")
    directory = control_directory(root, manifest)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gpu_check.json").unlink(missing_ok=True)
    xml = directory / "cuda_tests.xml"
    with (directory / "cuda_tests.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "tests/test_cuda_cost_pilot.py",
                "tests/test_cuda_xai.py",
                f"--junitxml={xml}",
            ],
            cwd=root,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    from explain.attention import explain_attention_rollout
    from explain.grad_x_input import explain_grad_x_input
    from explain.ig import explain_ig

    dataset = manifest["dataset_id"]
    spec = get_dataset(dataset)
    frame = select_length_pilot(
        pd.read_parquet(root / "data/processed" / dataset / "val.parquet"), dataset, count=2
    )
    texts = (
        frame.text.tolist()
        if spec.task_type == "sentiment"
        else list(zip(frame.premise, frame.hypothesis))
    )
    seed42 = next(r for r in manifest["checkpoints"] if r["seed"] == 42)
    model = TransformerPredictProba.load(
        root / seed42["checkpoint_path"], device=torch.device("cpu")
    )
    cpu = model.predict_proba(texts)
    targets = cpu.argmax(-1).tolist()
    cpu_ig = [
        explain_ig(model, [item], target=target, task=dataset, n_steps=4, backend="own")[0]
        for item, target in zip(texts, targets, strict=True)
    ]
    model.device = torch.device("cuda")
    model.model.to(model.device)
    gpu = model.predict_proba(texts)
    np.testing.assert_allclose(cpu, gpu, atol=2e-5, rtol=2e-5)
    batch = model.encode_for_attribution(texts)
    actual, _ = model.attribution_embeddings(batch)
    with torch.no_grad():
        embedded = model.attribution_logits(actual, batch).softmax(-1).cpu().numpy()
    np.testing.assert_allclose(gpu, embedded, atol=2e-5, rtol=2e-5)
    rows = []
    for item, target, reference in zip(texts, targets, cpu_ig, strict=True):
        gradient = explain_grad_x_input(model, [item], target=target, task=dataset)[0]
        own = explain_ig(model, [item], target=target, task=dataset, n_steps=4, backend="own")[0]
        captum = explain_ig(
            model, [item], target=target, task=dataset, n_steps=4, backend="captum"
        )[0]
        rollout = explain_attention_rollout(model, [item], target=target, task=dataset)[0]
        np.testing.assert_allclose(reference.importances(), own.importances(), atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(own.importances(), captum.importances(), atol=1e-4, rtol=1e-3)
        if (
            not np.isfinite(gradient.importances()).all()
            or not np.isfinite(rollout.importances()).all()
        ):
            raise RuntimeError("Nonfinite CUDA attribution")
        if not gradient.words() == own.words() == reference.words() == rollout.words():
            raise RuntimeError("CUDA source-word alignment mismatch")
        rows.append(
            {
                "target_index": target,
                "visible_words": len(gradient.attributions),
                "input_coverage": gradient.metadata["input_coverage"],
            }
        )
    synchronize_device(model.device)
    proof = {
        "status": "passed",
        "input_id": digest(manifest),
        "dataset_id": dataset,
        "implementation": manifest["implementation"],
        "runtime": _runtime_context(model.device),
        "training_run_id": seed42["run_id"],
        "checkpoint_sha256": seed42["checkpoint_sha256"],
        "checks": dict.fromkeys(GPU_FLAGS, True),
        "examples": rows,
        "cpu_cuda_max_abs_probability_difference": float(abs(cpu - gpu).max()),
        "cuda_tests": {
            "path": str(xml.relative_to(root)),
            "sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
        },
    }
    _write_json(directory / "checks" / f"{digest(proof)}.json", proof)
    _write_json(directory / "gpu_check.json", proof)
    gpu_check(root, manifest)  # also rejects skipped/incomplete CUDA pytest evidence
    del model, batch, actual
    gc.collect()
    return proof


def worker_command(root: Path, manifest: dict, task: dict) -> list[str]:
    """Translate the frozen plan to an explicit standalone runner invocation."""
    request = request_for(root, manifest, task)
    command = [
        sys.executable,
        "-u",
        str(root / "scripts/evaluate_explanations.py"),
        "--dataset",
        request.dataset_id,
        "--family",
        request.family,
        "--checkpoint",
        str(request.checkpoint),
        "--training-manifest",
        str(request.training_manifest),
        "--cohort",
        str(request.cohort_directory),
        "--method",
        request.method,
        "--split",
        request.cohort_split,
        "--device",
        "cuda",
        "--torch-threads",
        "4",
        "--batch-size",
        "8",
        "--steps",
        "50",
        "--ig-backend",
        "captum",
        "--ig-score",
        "logit",
        "--grad-score",
        "logit",
        "--aggregation",
        "sum",
        "--occlusion-mode",
        "delete",
        "--lime-samples",
        "500",
        "--lime-kernel-width",
        "25",
        "--lime-alpha",
        "1",
        "--lime-mode",
        "delete",
        "--shap-max-evals",
        "2049",
        "--shap-mode",
        "delete",
        "--k",
        "1",
        "5",
        "10",
        "20",
        "50",
        "--removals",
        "delete",
        "mask",
        "--ranking",
        "signed",
        "--results-dir",
        str(root / "results"),
    ]
    if request.method_seed is not None:
        command += ["--method-seed", str(request.method_seed)]
    if task["cost_pilot"]:
        command += ["--cost-pilot", "--diagnostic", "--limit", "10"]
    return command


def run_phase(root: Path, phase: str, *, max_new_jobs: int | None = None) -> dict:
    """Run pending tasks in isolated processes, stopping cleanly at a requested boundary."""
    root = root.resolve()
    manifest = load_input(root, verify_files=True)
    if phase == "plan":
        return {
            "dataset_id": manifest["dataset_id"],
            "research_jobs": plan_jobs(manifest["dataset_id"], "all"),
        }
    if max_new_jobs is not None and (type(max_new_jobs) is not int or max_new_jobs < 1):
        raise ValueError("max_new_jobs must be a positive integer")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable CUDA in Colab; no CPU fallback")
    torch.set_num_threads(4)
    if phase == "check":
        return check_cuda(root, manifest)
    if phase not in {"pilot", "fast", "slow", "all"}:
        raise ValueError("Unknown XAI phase")
    runtime = _runtime_context(torch.device("cuda"))
    require_ready(root, manifest, runtime, phase)
    tasks = plan_jobs(manifest["dataset_id"], phase)
    directory = control_directory(root, manifest)
    new = 0
    for task in tasks:
        progress = collect_progress(root, manifest)
        done = {
            task_key(p["task"])
            for p in progress
            if p["published"] is not None and p["definition"]["parameters"]["runtime"] == runtime
        }
        if task_key(task) in done:
            continue
        if max_new_jobs is not None and new >= max_new_jobs:
            break
        log_path = (
            directory
            / "logs"
            / f"{phase}-{task['training_seed']}-{task['method']}-{task['method_seed']}.log"
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Running {task}", flush=True)
        with log_path.open("a") as log:
            subprocess.run(
                worker_command(root, manifest, task),
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        load_input(root, verify_files=True)
        if _runtime_context(torch.device("cuda")) != runtime:
            raise ValueError("CUDA environment changed during XAI phase")
        progress = collect_progress(root, manifest)
        if not any(
            task_key(p["task"]) == task_key(task)
            and p["published"] is not None
            and p["definition"]["parameters"]["runtime"] == runtime
            for p in progress
        ):
            raise ValueError("Worker did not publish the requested complete task")
        new += 1
        _write_json(
            directory / f"{phase}_status.json",
            {
                "phase": phase,
                "new_jobs_this_invocation": new,
                **completion_state(root, manifest, progress),
            },
        )
    status = completion_state(root, manifest)
    current = collect_progress(root, manifest)
    done = {
        task_key(p["task"])
        for p in current
        if p["published"] is not None and p["definition"]["parameters"]["runtime"] == runtime
    }
    completed_phase = sum(task_key(task) in done for task in tasks)
    status.update(
        phase=phase,
        new_jobs_this_invocation=new,
        completed_phase_jobs=completed_phase,
        expected_phase_jobs=len(tasks),
        phase_complete=completed_phase == len(tasks),
    )
    _write_json(directory / f"{phase}_status.json", status)
    return status


def main(argv=None):
    """Execute one explicit Colab phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", choices=["plan", "check", "pilot", "fast", "slow", "all"], required=True
    )
    parser.add_argument("--max-new-jobs", type=int)
    args = parser.parse_args(argv)
    result = run_phase(ROOT, args.phase, max_new_jobs=args.max_new_jobs)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
