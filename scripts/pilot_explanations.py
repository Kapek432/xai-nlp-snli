"""Run isolated CPU cost-pilot workers on validation length ranks, with resumable XAI."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.runs import _write_json, fingerprint_files
from common.tasks import get_dataset
from eval.explanation_runs import _implementation
from eval.explanation_store import digest
from eval.published_jobs import load_published_job

METHODS = ["random", "grad_x_input", "attention_rollout", "occlusion", "ig", "lime", "shap"]


def run_pilot_suite(
    root: Path,
    imports: Path,
    results: Path,
    *,
    datasets: list[str],
    methods: list[str],
    count: int = 10,
    threads: int = 4,
    data_root: Path | None = None,
    device: str = "cpu",
) -> dict:
    """Run one fresh child per dataset/method and collect verified completed jobs.

    Args:
        root: Repository owning the evaluated code.
        imports: Verified local checkpoint inventory from the archive import.
        results: Results directory for isolated workers and the compact suite report.
        datasets: Selected dataset identifiers.
        methods: Selected supported methods, each run in a separate process.
        count: Number of validation length ranks per model/method.
        threads: Positive CPU intra-op thread count recorded in job identity.
        data_root: Optional prepared dataset parent, default data/processed.
        device: Explicit CPU or CUDA worker device; CUDA availability is checked by the runner.

    Returns:
        Explicit suite completeness plus verified per-job profiles; failures retain progress.

    Raises:
        ValueError: If options or source bindings change during dispatch.
    """
    if (
        device not in {"cpu", "cuda"}
        or type(count) is not int
        or count < 1
        or type(threads) is not int
        or threads < 1
        or not datasets
        or len(set(datasets)) != len(datasets)
        or not methods
        or len(set(methods)) != len(methods)
        or not set(methods) <= set(METHODS)
    ):
        raise ValueError("Invalid unique dataset/method selection, count or threads")
    root, imports, results = root.resolve(), imports.resolve(), results.resolve()
    data_root = data_root.resolve() if data_root is not None else None
    inventory = json.loads(imports.read_text())
    source = _implementation(root)
    bound_imports = fingerprint_files([imports], root)
    results.mkdir(parents=True, exist_ok=True)
    logs = results / "large/cost_pilot_logs"
    logs.mkdir(parents=True, exist_ok=True)
    report = {
        "scope": "validation_cost_pilot_not_method_quality_evaluation",
        "complete": False,
        "expected_jobs": len(datasets) * len(methods),
        "count_per_job": count,
        "training_seed": 42,
        "stochastic_method_seed": 101,
        "cpu_threads": threads,
        "device": device,
        "input_inventory": bound_imports,
        "implementation_sha256": digest(source),
        "method_budgets": {"ig_steps": 50, "lime_samples": 500, "shap_max_evals": 2049},
        "jobs": [],
    }
    path = results / "cost_pilot_summary.json"
    for dataset in datasets:
        spec = get_dataset(dataset)
        run = next(r for r in inventory["datasets"][dataset]["runs"] if r["seed"] == 42)
        training_manifest = root / run["history_directory"] / "manifest.json"
        training = json.loads(training_manifest.read_text())
        if training.get("seed") != 42:
            raise ValueError(
                "Cost pilot requires actual training seed 42, not only its inventory label"
            )
        for method in methods:
            if (
                _implementation(root) != source
                or fingerprint_files([imports], root) != bound_imports
            ):
                raise ValueError("Pilot implementation or inventory changed during dispatch")
            command = [
                sys.executable,
                "-u",
                str(root / "scripts/evaluate_explanations.py"),
                "--dataset",
                dataset,
                "--family",
                "distilbert" if spec.language == "en" else "herbert",
                "--checkpoint",
                str(root / run["checkpoint_path"]),
                "--training-manifest",
                str(root / run["history_directory"] / "manifest.json"),
                "--cohort",
                str((data_root or root / "data/processed") / dataset),
                "--method",
                method,
                "--cost-pilot",
                "--diagnostic",
                "--limit",
                str(count),
                "--torch-threads",
                str(threads),
                "--device",
                device,
                "--batch-size",
                "8",
                "--steps",
                "50",
                "--lime-samples",
                "500",
                "--shap-max-evals",
                "2049",
                "--results-dir",
                str(results),
            ]
            if method in {"random", "lime", "shap"}:
                command += ["--method-seed", "101"]
            log = logs / f"{dataset}--{method}--{uuid4().hex[:8]}.log"
            print(f"Starting {dataset}/{method}, {count} validation lengths", flush=True)
            process = subprocess.run(command, capture_output=True, text=True, cwd=root)
            log.write_text(process.stdout + process.stderr)
            if process.returncode:
                report["failed_job"] = {
                    "dataset": dataset,
                    "method": method,
                    "exit_code": process.returncode,
                    "log": str(log),
                }
                _write_json(path, report)
                return report
            status = json.loads(process.stdout.strip().splitlines()[-1])
            namespace = results / "experiments" / status["experiment_id"]
            job = load_published_job(namespace)
            if (
                job.summary.get("purpose") != "cost_pilot"
                or job.summary.get("training_seed") != 42
                or job.summary.get("method") != method
                or job.summary["evaluated_n"] != count
                or digest(job.definition["parameters"]["implementation"]) != digest(source)
                or _implementation(root) != source
            ):
                raise ValueError("Worker result does not match the complete pilot definition")
            report["jobs"].append(
                {
                    "dataset_id": dataset,
                    "method": method,
                    **{
                        k: job.summary[k]
                        for k in (
                            "experiment_id",
                            "run_id",
                            "training_seed",
                            "method_seed",
                            "evaluated_n",
                            "cohort_n",
                            "cohort_id",
                            "cost_profile",
                        )
                    },
                    "namespace": str(namespace),
                    "log": str(log),
                }
            )
            _write_json(path, report)
            print(f"Completed {dataset}/{method}: {count}/{count}", flush=True)
    report["complete"] = len(report["jobs"]) == report["expected_jobs"]
    _write_json(path, report)
    return report


def main(argv: list[str] | None = None) -> dict:
    """Execute the isolated pilot; return a report whose completeness is explicit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", nargs="+", default=["sst2", "snli", "polemo2", "cdsc_e"])
    parser.add_argument("--method", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--imports", type=Path, default=ROOT / "results/transformer_training_local_import.json"
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    return run_pilot_suite(
        ROOT,
        args.imports,
        args.results_dir,
        datasets=args.dataset,
        methods=args.method,
        count=args.count,
        threads=args.threads,
        device=args.device,
    )


if __name__ == "__main__":
    result = main()
    raise SystemExit(0 if result["complete"] else 1)
