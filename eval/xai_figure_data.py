"""Matched-cohort figure data from immutable publications, without model inference."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from eval.explanation_statistics import compare_jobs, summarize_job
from eval.explanation_store import digest
from eval.published_jobs import PublishedJob, load_published_job

METHODS = ("ig", "grad_x_input", "attention_rollout", "occlusion", "lime", "shap", "random")
STOCHASTIC = {"random", "lime", "shap"}


def fingerprint(path: Path) -> dict:
    """Return streamed file identity for data and figure provenance."""
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"sha256": checksum, "size": path.stat().st_size}


def read_bound_sources(root: Path, verification: Path) -> tuple[dict, dict, dict]:
    """Reject changed original statistics/import reports before using their records."""
    proof = json.loads(verification.read_text())
    sources = {}
    payloads = []
    for field, checksum in (
        ("statistics_path", "statistics_sha256"),
        ("import_report", "import_report_sha256"),
    ):
        path = root / proof[field]
        info = fingerprint(path)
        if info["sha256"] != proof[checksum]:
            raise ValueError(f"Source SHA-256 mismatch: {field}")
        sources[proof[field]] = info
        payloads.append(json.loads(path.read_text()))
    sources[str(verification.relative_to(root))] = fingerprint(verification)
    return payloads[0], payloads[1], sources


def common_ids(jobs: list[PublishedJob], *, expected_n: int = 250) -> list[str]:
    """Use the exact declared slow cohort, never a silently smaller intersection."""
    if any(job.summary["scope"] == "diagnostic" for job in jobs):
        raise ValueError("Diagnostic jobs cannot enter research figures")
    slow = [set(job.examples) for job in jobs if job.summary["scope"] == "slow"]
    if not slow or len(slow[0]) != expected_n or any(ids != slow[0] for ids in slow):
        raise ValueError("All slow jobs must have exactly the same expected ID set")
    ids = sorted(slow[0])
    reference = jobs[0].examples
    for job in jobs:
        if not set(ids).issubset(job.examples):
            raise ValueError("A source job is missing common IDs")
        for key in ids:
            if any(job.examples[key][f] != reference[key][f] for f in ("input_sha256", "label")):
                raise ValueError("Common IDs refer to different input hashes or labels")
    return ids


def matched_analysis(
    jobs: list[PublishedJob],
    *,
    expected_n: int = 250,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Bootstrap each checkpoint/method seed on common IDs and pair with its random."""
    ids = common_ids(jobs, expected_n=expected_n)
    keys = [
        (j.definition["training_seed"], j.definition["method"], j.definition["method_seed"])
        for j in jobs
    ]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate experimental conditions would pool or duplicate seeds")
    views = [
        replace(
            job,
            examples={i: job.examples[i] for i in ids},
            scores={
                condition: {i: scores[i] for i in ids} for condition, scores in job.scores.items()
            },
        )
        for job in jobs
    ]
    options = {"n_resamples": n_resamples, "confidence": confidence, "seed": seed}
    baseline = {
        (job.definition["training_seed"], job.definition["method_seed"]): job
        for job in views
        if job.definition["method"] == "random"
    }
    comparisons, records = [], []
    for source, view in zip(jobs, views, strict=True):
        definition = view.definition
        method, method_seed = definition["method"], definition["method_seed"]
        record = {
            key: definition[key]
            for key in (
                "experiment_id",
                "training_seed",
                "method",
                "method_seed",
                "checkpoint_sha256",
            )
        }
        excluded = sorted(set(source.examples) - set(ids))
        record.update(
            run_id=source.summary["run_id"],
            source_scope=source.summary["scope"],
            source_n=len(source.examples),
            excluded_n=len(excluded),
            excluded_ids_sha256=digest(excluded),
            statistics=summarize_job(view, **options),
        )
        records.append(record)
        if method != "random":
            random_seed = method_seed if method in STOCHASTIC else 101
            random = baseline.get((definition["training_seed"], random_seed))
            if random is None:
                raise ValueError("Matching random training/method seed is required")
            comparison = compare_jobs(view, random, **options)
            comparison.update(
                scope="common_matched_ids",
                training_seed=definition["training_seed"],
                method=method,
                method_seed=method_seed,
                random_method_seed=random_seed,
            )
            comparisons.append(comparison)
    return {
        "scope": "conditional_common_matched_ids",
        "common_n": len(ids),
        "common_ids": ids,
        "common_ids_sha256": digest(ids),
        "unique_input_hashes": len({jobs[0].examples[i]["input_sha256"] for i in ids}),
        "bootstrap": options,
        "resampling_unit": "example_id",
        "ci": "pointwise conditional percentile; no multiplicity correction",
        "seed_uncertainty": "separate conditions, not pooled or resampled",
        "jobs": records,
        "comparisons": comparisons,
    }


def load_sst2_jobs(root: Path, statistics: dict, imported: dict) -> list[PublishedJob]:
    """Require the complete frozen SST-2 matrix and exact imported publications."""
    expected = {
        (training, method, method_seed)
        for training in (42, 43, 44)
        for method in METHODS
        for method_seed in ((101, 102, 103) if method in STOCHASTIC else (None,))
    }
    observed = {(j["training_seed"], j["method"], j["method_seed"]) for j in statistics["jobs"]}
    if len(statistics["jobs"]) != 39 or observed != expected or not imported["status"]["complete"]:
        raise ValueError("All 39 research conditions of the completed SST2 import are required")
    import_index = {j["experiment_id"]: j for j in imported["jobs"]}
    loaded = []
    for record in statistics["jobs"]:
        job = load_published_job(root / "results/experiments" / record["experiment_id"])
        original = import_index[record["experiment_id"]]
        if record["dataset_id"] != "sst2" or job.definition["variant"]["dataset_id"] != "sst2":
            raise ValueError("Only SST2 jobs can enter these figures")
        for key in ("training_seed", "method", "method_seed", "checkpoint_sha256"):
            if job.definition[key] != record[key] or original[key] != record[key]:
                raise ValueError("Statistics and imported publication conditions differ")
        if (
            job.summary["run_id"] != record["run_id"]
            or original["run_id"] != record["run_id"]
            or original["cost_pilot"]
            or original["evaluated_n"] != len(job.examples)
        ):
            raise ValueError("Publication run or research scope differs from imported evidence")
        loaded.append(job)
    return loaded
