"""Explicit Transformer XAI job matrix and shared parameters for the Colab workflow."""

from __future__ import annotations

from pathlib import Path

from common.tasks import get_dataset
from eval.explanation_runs import EvaluationRequest

FAST = ("random", "grad_x_input", "attention_rollout", "ig")
SLOW = ("occlusion", "lime", "shap")
STOCHASTIC = {"random", "lime", "shap"}


def plan_jobs(dataset: str, phase: str) -> list[dict]:
    """Build 39 research jobs, or seven distinct validation GPU-pilot jobs.

    Args:
        dataset: Canonical dataset identifier.
        phase: pilot, fast, slow or all.

    Returns:
        Stable tasks with explicit model/method seeds, split and diagnostic status.

    Raises:
        ValueError: If phase or dataset is invalid.
    """
    get_dataset(dataset)
    if phase not in {"pilot", "fast", "slow", "all"}:
        raise ValueError("Invalid XAI phase")
    methods = FAST if phase == "fast" else SLOW if phase == "slow" else FAST + SLOW
    jobs = []
    for seed in [42] if phase == "pilot" else [42, 43, 44]:
        for method in methods:
            seeds = [101] if phase == "pilot" else [101, 102, 103]
            for method_seed in seeds if method in STOCHASTIC else [None]:
                jobs.append(
                    {
                        "dataset_id": dataset,
                        "training_seed": seed,
                        "method": method,
                        "method_seed": method_seed,
                        "split": "full" if method in FAST or phase == "pilot" else "slow",
                        "cost_pilot": phase == "pilot",
                        "limit": 10 if phase == "pilot" else None,
                    }
                )
    return jobs


def task_key(task: dict) -> tuple:
    """Identify a planned task without conflating validation pilot and test evaluation."""
    return (
        task["training_seed"],
        task["method"],
        task["method_seed"],
        task["split"],
        task["cost_pilot"],
    )


def request_for(root: Path, manifest: dict, task: dict) -> EvaluationRequest:
    """Bind a task to the packaged checkpoint and explicit shared evaluation settings.

    Args:
        root: Extracted project root.
        manifest: Verified XAI input manifest.
        task: Entry returned by plan_jobs.

    Returns:
        Request using current pilot budgets, fixed target policy and declared cohorts.
    """
    dataset = manifest["dataset_id"]
    if task["dataset_id"] != dataset:
        raise ValueError("Task dataset differs from packaged input")
    run = next(r for r in manifest["checkpoints"] if r["seed"] == task["training_seed"])
    return EvaluationRequest(
        dataset_id=dataset,
        family="distilbert" if get_dataset(dataset).language == "en" else "herbert",
        checkpoint=root / run["checkpoint_path"],
        training_manifest=root / run["training_manifest"],
        cohort_directory=(
            root / "data/processed" / dataset
            if task["cost_pilot"]
            else root / manifest["cohort_directory"]
        ),
        method=task["method"],
        method_seed=task["method_seed"],
        cohort_split=task["split"],
        diagnostic=task["cost_pilot"],
        limit=task["limit"],
        cost_pilot=task["cost_pilot"],
        k_percents=(1, 5, 10, 20, 50),
        removals=("delete", "mask"),
        ranking="signed",
        batch_size=8,
        ig_steps=50,
        ig_backend="captum",
        ig_score="logit",
        aggregation="sum",
        grad_score="logit",
        lime_samples=500,
        lime_kernel_width=25,
        lime_ridge_alpha=1,
        lime_mode="delete",
        shap_max_evals=2049,
        shap_mode="delete",
        occlusion_mode="delete",
    )
