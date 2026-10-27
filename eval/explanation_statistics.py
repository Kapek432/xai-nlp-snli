"""Conditional example-level intervals and paired contrasts from verified XAI publications."""

from __future__ import annotations

import copy
import importlib.metadata
import math
import platform
from pathlib import Path

from common.runs import ExperimentRun, _key, _write_json, fingerprint_files
from eval.bootstrap import bootstrap_mean, paired_mean_difference
from eval.explanation_store import digest, job_lock
from eval.published_jobs import PublishedJob, load_published_job


def _check_scope(job, allow_diagnostic):
    if job.summary["scope"] == "diagnostic" and not allow_diagnostic:
        raise ValueError("Analysis of diagnostic results requires explicit allow_diagnostic")


def summarize_job(
    job: PublishedJob,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    allow_diagnostic: bool = False,
) -> list[dict]:
    """Compute conditional pointwise intervals separately for every metric condition.

    Args:
        job: Integrity-checked completed job.
        n_resamples: Number of example-level resamples.
        confidence: Pointwise confidence level.
        seed: Bootstrap seed, not a training or explanation replication.
        allow_diagnostic: Explicitly permit a diagnostic publication.

    Returns:
        One interval per removal/k/metric, conditional on this checkpoint/method seed.
    """
    _check_scope(job, allow_diagnostic)
    results = []
    for (removal, k, metric), scores in sorted(job.scores.items()):
        interval = bootstrap_mean(
            [scores[key] for key in sorted(scores)],
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        )
        results.append(
            {
                **interval,
                "removal": removal,
                "k_percent": k,
                "metric": metric,
                "higher_is_better": metric == "comprehensiveness",
                "resampling_unit": "example_id",
                "training_seed": job.definition["training_seed"],
                "method_seed": job.definition["method_seed"],
                "conditional_on_checkpoint_and_method_seed": True,
            }
        )
    return results


def _check_comparable(left, right):
    a, b = left.definition, right.definition
    for key in ("protocol_id", "variant", "training_seed", "checkpoint_sha256"):
        if a[key] != b[key]:
            raise ValueError(f"Paired conditions differ in checkpoint/training context: {key}")
    for key in (
        "training_manifest_sha256",
        "training_run_id",
        "checkpoint_files",
        "cohort_files",
        "metrics",
        "implementation",
        "runtime",
    ):
        if a["parameters"][key] != b["parameters"][key]:
            raise ValueError(f"Paired conditions differ in shared evaluation conditions: {key}")
    if a["parameters"]["method_options"]["target"] != b["parameters"]["method_options"]["target"]:
        raise ValueError("Paired conditions differ in target policy")
    if (left.summary["scope"] == "diagnostic") != (right.summary["scope"] == "diagnostic"):
        raise ValueError("Diagnostic and research conditions cannot be paired")
    if set(left.scores) != set(right.scores):
        raise ValueError("Paired metric grids differ")
    for key in set(left.examples) & set(right.examples):
        first, second = left.examples[key], right.examples[key]
        if any(
            first[field] != second[field] for field in ("input_sha256", "label", "target_index")
        ):
            raise ValueError("Paired IDs refer to different inputs, labels or targets")
        if not math.isclose(
            first["original_target_probability"],
            second["original_target_probability"],
            rel_tol=0,
            abs_tol=1e-6,
        ):
            raise ValueError("Paired original probabilities do not match the fixed model")


def compare_jobs(
    left: PublishedJob,
    right: PublishedJob,
    *,
    intersection: bool = False,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    allow_diagnostic: bool = False,
) -> dict:
    """Bootstrap matched left-minus-right scores, never pooling checkpoints or seeds.

    Args:
        left: Left condition on a fixed checkpoint.
        right: Right method/parameter/seed condition on the same checkpoint and source cohort.
        intersection: Explicitly use shared IDs, recording excluded IDs and original counts.
        n_resamples: Number of paired example-level resamples.
        confidence: Pointwise, unadjusted confidence level.
        seed: Local bootstrap seed.
        allow_diagnostic: Allow diagnostic pairs without promoting their scope.

    Returns:
        Paired contrasts per k/removal/metric; positive favors left for comp and
        negative favors left for suff. Training and explanation seed uncertainty
        is not estimated by these conditional intervals.

    Raises:
        ValueError: If fixed conditions, IDs or paired targets are incompatible.
    """
    _check_scope(left, allow_diagnostic)
    _check_scope(right, allow_diagnostic)
    _check_comparable(left, right)
    results = []
    for removal, k, metric in sorted(left.scores):
        interval = paired_mean_difference(
            left.scores[(removal, k, metric)],
            right.scores[(removal, k, metric)],
            intersection=intersection,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        )
        results.append(
            {
                **interval,
                "removal": removal,
                "k_percent": k,
                "metric": metric,
                "resampling_unit": "example_id",
                "favorable_direction": "positive" if metric == "comprehensiveness" else "negative",
            }
        )
    return {
        "left_experiment_id": left.definition["experiment_id"],
        "right_experiment_id": right.definition["experiment_id"],
        "scope": left.summary["scope"]
        if left.summary["scope"] == right.summary["scope"]
        else "matched_intersection",
        "results": results,
    }


def analyze_jobs(
    root: Path,
    results: Path,
    config: dict,
    jobs: list[Path],
    *,
    pairs: list[tuple[Path, Path]] | None = None,
    intersection: bool = False,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    allow_diagnostic: bool = False,
) -> dict:
    """Publish separate conditional estimates and explicit paired comparisons.

    Args:
        root: Current project root containing analysis implementation.
        results: Output root; analyses are stored under statistics/<analysis_id>.
        config: Non-secret defaults used for execution provenance.
        jobs: Completed published job directories; no checkpoint or dataset is opened.
        pairs: Explicit left/right paths, both present in jobs.
        intersection: Allow unmatched sets only with an explicit drop audit.
        n_resamples: Number of local example-level resamples.
        confidence: Pointwise, unadjusted confidence level.
        seed: Bootstrap RNG seed, kept separate from training/method seeds.
        allow_diagnostic: Permit diagnostic sources and label the whole analysis diagnostic.

    Returns:
        Versioned report containing per-job intervals and conditional paired effects.

    Raises:
        ValueError: If sources/settings/matching or fingerprints are inconsistent.
    """
    root, results = root.resolve(), results.resolve()
    if not jobs:
        raise ValueError("At least one completed job is required")
    loaded = [load_published_job(Path(path)) for path in jobs]
    if len({job.definition["experiment_id"] for job in loaded}) != len(loaded):
        raise ValueError("Duplicate job inputs would double-count the same experiment")
    by_path = {job.directory: job for job in loaded}
    for job in loaded:
        _check_scope(job, allow_diagnostic)
    paired = []
    for a, b in pairs or []:
        if Path(a).resolve() not in by_path or Path(b).resolve() not in by_path:
            raise ValueError("Every paired condition must be listed in jobs")
        paired.append((by_path[Path(a).resolve()], by_path[Path(b).resolve()]))
    # Validate even a report that has no pair/group results before creating artifacts.
    bootstrap_mean([0.0, 0.0], n_resamples=n_resamples, confidence=confidence, seed=seed)
    inputs = {}
    for job in loaded:
        for path, info in job.inputs.items():
            key = _key(path, root)
            if key in inputs and inputs[key] != info:
                raise ValueError("Published inputs changed between job reads")
            inputs[key] = info
    paths = [Path(name) if Path(name).is_absolute() else root / name for name in inputs]
    if fingerprint_files(paths, root) != inputs:
        raise ValueError("Published input artifacts changed while loading analysis")
    implementation = fingerprint_files(
        [
            root / name
            for name in (
                "eval/bootstrap.py",
                "eval/published_jobs.py",
                "eval/explanation_statistics.py",
                "eval/explanation_store.py",
                "common/experiments.py",
                "common/runs.py",
                "scripts/package_colab_stage3.py",
                "scripts/analyze_explanations.py",
            )
        ],
        root,
    )
    options = {"n_resamples": n_resamples, "confidence": confidence, "seed": seed}
    records = [
        {
            "experiment_id": job.definition["experiment_id"],
            "run_id": job.summary["run_id"],
            "dataset_id": job.definition["variant"]["dataset_id"],
            "checkpoint_sha256": job.definition["checkpoint_sha256"],
            "training_seed": job.definition["training_seed"],
            "method": job.definition["method"],
            "method_seed": job.definition["method_seed"],
            "scope": job.summary["scope"],
            "statistics": summarize_job(job, allow_diagnostic=allow_diagnostic, **options),
        }
        for job in loaded
    ]
    comparisons = [
        compare_jobs(a, b, intersection=intersection, allow_diagnostic=allow_diagnostic, **options)
        for a, b in paired
    ]
    context = {
        "jobs": [
            {"experiment_id": job.definition["experiment_id"], "run_id": job.summary["run_id"]}
            for job in loaded
        ],
        "pairs": [
            (a.definition["experiment_id"], b.definition["experiment_id"]) for a, b in paired
        ],
        "bootstrap": options,
        "intersection": intersection,
        "allow_diagnostic": allow_diagnostic,
        "inputs": inputs,
        "implementation": implementation,
        "python_version": platform.python_version(),
        "numpy_version": importlib.metadata.version("numpy"),
    }
    analysis_id = "bootstrap--" + digest(context)
    output_root = results / "statistics" / analysis_id
    settings = copy.deepcopy(config)
    settings["seed"] = seed
    with (
        job_lock(output_root),
        ExperimentRun(root, output_root, "explanation_statistics", settings, paths) as run,
    ):
        if run.manifest["inputs"] != inputs or any(
            run.manifest["source_fingerprints"].get(name) != info
            for name, info in context["implementation"].items()
        ):
            raise ValueError("Analysis inputs or implementation differ from bound results")
        report = {
            "schema_version": 1,
            "analysis_id": analysis_id,
            "run_id": run.run_id,
            "scope": "diagnostic"
            if any(job.summary["scope"] == "diagnostic" for job in loaded)
            else "conditional_example_inference",
            "resampling_unit": "example_id",
            "resampling_design": "iid_examples_with_replacement",
            "dependence_assumption": "independent_example_ids_not_source_clusters",
            "seed_variability": "separate_jobs_not_resampled",
            "ci_method": "percentile",
            "multiplicity": "pointwise_unadjusted",
            "bootstrap_seed": seed,
            "n_resamples": n_resamples,
            "confidence": confidence,
            "context": context,
            "jobs": records,
            "comparisons": comparisons,
        }
        path = run.directory / "statistics.json"
        _write_json(path, report)
        run.publish({path: output_root / path.name})
    return report
