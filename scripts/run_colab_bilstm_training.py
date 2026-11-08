"""Automatically restore, train and externally back up completed BiLSTM jobs."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import yaml

import neural.bilstm_experiments as experiments
from neural.bilstm_backups import TrainingBackups
from neural.bilstm_bundle import verify_input


def check_readiness(root: Path, bundle: dict, device: str):
    """Require imported compatible T4 measurements before real CUDA training."""
    if device == "cpu":
        return
    proof = json.loads((root / "resources/bilstm_cuda_readiness.json").read_text())
    if not proof.get("cuda_validated") or not proof.get("complete"):
        raise ValueError("A completed CUDA pilot is required")
    expected = bundle["pilot_jobs"]
    actual = [
        {key: job[key] for key in ("dataset", "architecture", "embedding")} for job in proof["jobs"]
    ]
    if sorted(actual, key=str) != sorted(expected, key=str):
        raise ValueError("CUDA readiness matrix differs")
    for job in proof["jobs"]:
        if (
            job["gpu_name"] != torch.cuda.get_device_name()
            or job["torch"] != torch.__version__
            or job["cuda_runtime"] != torch.version.cuda
        ):
            raise ValueError("GPU/torch runtime differs from verified CUDA pilot")
        if any(
            bundle["files"].get(name) != info for name, info in job["input_fingerprints"].items()
        ):
            raise ValueError("Model/data/config differ from verified CUDA pilot")


def run_training(
    root: Path,
    backup_directory: Path,
    *,
    device: str = "cuda",
    datasets: list[str] | None = None,
    max_new_jobs: int | None = None,
) -> dict:
    """Continue automatically at completed-trial boundaries, stopping on backup errors."""
    root = root.resolve()
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Requested device unavailable")
    if max_new_jobs is not None and max_new_jobs < 1:
        raise ValueError("max_new_jobs must be positive")
    if backup_directory.resolve().is_relative_to(root):
        raise ValueError("Backup directory must be outside the ephemeral project")
    torch.set_num_threads(4)
    bundle = verify_input(root)
    check_readiness(root, bundle, device)
    datasets = datasets or bundle["datasets"]
    if (
        not datasets
        or len(datasets) != len(set(datasets))
        or not set(datasets) <= set(bundle["datasets"])
    ):
        raise ValueError("Invalid selected datasets")
    jobs = [job for job in bundle["pilot_jobs"] if job["dataset"] in datasets]
    config = yaml.safe_load((root / "configs/bilstm_variants.yaml").read_text())
    config["paths"] = {key: str(root / value) for key, value in config["paths"].items()}
    store = TrainingBackups(backup_directory, bundle)
    runtime = experiments.training_runtime(torch.device(device))
    for entry in store.head["objects"].values():
        if entry["kind"] == "bilstm_completed_history" and entry.get("runtime") != runtime:
            raise ValueError(
                "Training runtime changed; restore the recorded software/GPU environment"
            )
    store.restore(root)
    before = store.save(root)["completed_jobs"]
    scope_expected = 0
    for job in jobs:
        source = None
        if job["embedding"] != "scratch":
            from common.tasks import get_dataset

            name = f"{job['embedding']}_{get_dataset(job['dataset']).language}_300"
            source = json.loads((root / f"resources/embeddings/{name}.json").read_text())
        options = dict(
            config=config,
            dataset_id=job["dataset"],
            embedding=job["embedding"],
            architecture=job["architecture"],
            source=source,
            device=torch.device(device),
        )
        scope_expected += len(
            experiments.variant_grid(
                config, job["dataset"], job["embedding"], source, job["architecture"]
            )
        )
        scope_expected += len(config["experiment_protocol"]["training_seeds"])
        while True:
            result = experiments.run_variants(**options, phase="tune", max_new_trials=1)
            status = store.save(root)
            print(json.dumps({**job, "phase": "tune", **status}), flush=True)
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            if max_new_jobs and status["completed_jobs"] - before >= max_new_jobs:
                return {"complete": False, **status}
            if result["complete"]:
                break
        for seed in config["experiment_protocol"]["training_seeds"]:
            experiments.run_variants(**options, phase="train", seed=seed)
            status = store.save(root)
            print(json.dumps({**job, "phase": "train", "seed": seed, **status}), flush=True)
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            if max_new_jobs and status["completed_jobs"] - before >= max_new_jobs:
                return {"complete": False, **status}
    return {
        "complete": True,
        "datasets": datasets,
        "device": device,
        "scope_expected_jobs": scope_expected,
        "all_bundle_datasets": datasets == bundle["datasets"],
        **store.status(),
    }


def main():
    """Run one persistent controller; default scope is the entire bundled matrix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--max-new-jobs", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not args.backup_dir.resolve().is_relative_to(
        Path("/content/drive/MyDrive")
    ):
        parser.error(
            "CUDA controller requires a mounted Google Drive backup under /content/drive/MyDrive"
        )
    print(
        json.dumps(
            run_training(
                ROOT,
                args.backup_dir,
                device=args.device,
                datasets=args.datasets,
                max_new_jobs=args.max_new_jobs,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
