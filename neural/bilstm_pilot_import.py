"""Verify completed CUDA pilot outputs against the exact immutable input ZIP."""

from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

from common.archives import extract_verified, verified_archive
from common.runs import fingerprint_files
from common.tasks import get_dataset
from neural.bilstm_bundle import MANIFEST, pilot_jobs

OUTPUT_MANIFEST = "bilstm_pilot_output_manifest.json"


def _positive(value) -> bool:
    return type(value) in {int, float} and math.isfinite(value) and value > 0


def import_cuda_pilot(input_archive: Path, results_archive: Path, destination: Path) -> dict:
    """Reject incomplete, CPU, mismatched or numerically invalid pilot results.

    Archive hashes bind reported measurements to files; they are not independent
    hardware attestation. No changes are made to either original archive.
    """
    with verified_archive(input_archive, MANIFEST) as (source_zip, bundle):
        if bundle.get("kind") != "bilstm_training_input":
            raise ValueError("Wrong input archive kind")
        expected = pilot_jobs(bundle["datasets"])
        if expected != bundle["pilot_jobs"]:
            raise ValueError("Invalid input pilot matrix")
        config = yaml.safe_load(source_zip.read("configs/bilstm_variants.yaml"))
        settings = config["bilstm_variants"]
        with verified_archive(results_archive, OUTPUT_MANIFEST) as (result_zip, output):
            if (
                output.get("kind") != "bilstm_pilot_output"
                or output.get("bundle_id") != bundle["bundle_id"]
                or output.get("device") != "cuda"
                or output.get("complete") is not True
                or output.get("cuda_validated") is not True
                or output.get("expected_jobs") != expected
                or output.get("completed_jobs") != expected
            ):
                raise ValueError("Requires a complete matching CUDA pilot")
            names = {
                "--".join(job[key] for key in ("dataset", "architecture", "embedding")): job
                for job in expected
            }
            expected_paths = {
                f"results/bilstm_gpu_pilot/{bundle['bundle_id']}/{name}--cuda.json"
                for name in names
            }
            if set(output["files"]) != expected_paths:
                raise ValueError("Pilot job inventory differs")
            jobs = []
            for name, definition in names.items():
                path = f"results/bilstm_gpu_pilot/{bundle['bundle_id']}/{name}--cuda.json"
                job = json.loads(result_zip.read(path))
                if (
                    any(job.get(key) != value for key, value in definition.items())
                    or job.get("bundle_id") != bundle["bundle_id"]
                    or job.get("device") != "cuda"
                    or job.get("cuda_validated") is not True
                ):
                    raise ValueError("Pilot job context differs")
                dataset = definition["dataset"]
                inputs = {
                    "configs/bilstm_variants.yaml",
                    f"data/processed/{dataset}/summary.json",
                    f"data/processed/{dataset}/train.parquet",
                }
                inputs.update(
                    f"neural/{module}.py"
                    for module in (
                        "bilstm_cuda_pilot",
                        "bilstm",
                        "attribution",
                        "embeddings",
                        "encoding",
                        "training",
                        "tokenizer",
                        "vocab",
                    )
                )
                if definition["embedding"] != "scratch":
                    resource = f"{definition['embedding']}_{get_dataset(dataset).language}_300"
                    inputs.update(
                        f"resources/embeddings/{resource}.{suffix}" for suffix in ("json", "vec")
                    )
                recorded = job.get("input_fingerprints", {})
                if set(recorded) != inputs or any(
                    bundle["files"].get(key) != info for key, info in recorded.items()
                ):
                    raise ValueError("Job input fingerprints differ from input ZIP")
                if (
                    job.get("hidden_size") != max(settings["grid"]["hidden_size"])
                    or job.get("batch_size_requested") != max(settings["grid"]["batch_size"])
                    or job.get("embed_dim") != 300
                    or job.get("max_len") != settings["datasets"][dataset]["max_len"]
                    or job.get("seed") != 42
                ):
                    raise ValueError("Pilot settings differ from protocol")
                if (
                    type(job.get("batch_size_actual")) is not int
                    or not 0 < job["batch_size_actual"] <= job["batch_size_requested"]
                    or len(job.get("retained_lengths", [])) != job["batch_size_actual"]
                    or any(
                        type(n) is not int or not 0 < n <= job["max_len"]
                        for n in job["retained_lengths"]
                    )
                ):
                    raise ValueError("Invalid batch/length measurements")
                if (
                    len(job.get("training_step_seconds", [])) != 3
                    or not all(_positive(t) for t in job["training_step_seconds"])
                    or not _positive(job.get("xai_backward_seconds"))
                    or not _positive(job.get("gpu_total_memory"))
                    or not job.get("gpu_name")
                    or not job.get("cuda_runtime")
                ):
                    raise ValueError("Invalid CUDA timing/runtime measurements")
                for field in ("training_peaks", "xai_peaks"):
                    peaks = job.get(field) or {}
                    allocated, reserved = peaks.get("allocated_bytes"), peaks.get("reserved_bytes")
                    if (
                        not _positive(allocated)
                        or not _positive(reserved)
                        or not allocated <= reserved <= job["gpu_total_memory"]
                    ):
                        raise ValueError("Invalid CUDA memory measurements")
                parity = job.get("prediction_parity_max_abs")
                if (
                    type(parity) not in {int, float}
                    or not math.isfinite(parity)
                    or not 0 <= parity <= 1e-4
                ):
                    raise ValueError("Invalid prediction parity measurement")
                jobs.append(job)
    extract_verified(results_archive, OUTPUT_MANIFEST, destination)
    return {
        "complete": True,
        "cuda_validated": True,
        "bundle_id": bundle["bundle_id"],
        "input_archive_fingerprint": fingerprint_files([input_archive], input_archive.parent),
        "results_archive_fingerprint": fingerprint_files([results_archive], results_archive.parent),
        "import_directory": str(destination),
        "jobs": jobs,
        "max_training_allocated_bytes": max(j["training_peaks"]["allocated_bytes"] for j in jobs),
        "max_training_reserved_bytes": max(j["training_peaks"]["reserved_bytes"] for j in jobs),
        "max_xai_allocated_bytes": max(j["xai_peaks"]["allocated_bytes"] for j in jobs),
        "max_prediction_parity_abs": max(j["prediction_parity_max_abs"] for j in jobs),
        "scope": "reported CUDA bounded pilot, exact source/data bindings; not full training or IG",
    }
