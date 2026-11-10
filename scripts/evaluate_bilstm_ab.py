"""Compare fastText BiLSTM A and B on the shared NLI test cohorts."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from api.settings import load_settings
from common.config import PROJECT_ROOT, load_config
from common.runs import _write_json
from eval.bilstm_method_comparison import CONDITIONS
from eval.bootstrap import paired_mean_difference
from eval.explanation_runs import EvaluationRequest, run_explanations
from eval.published_jobs import load_published_job

DATASETS = ("snli", "cdsc_e")
FAST = ("random", "grad_x_input", "occlusion")
SLOW = ("lime", "shap")


def evaluate(dataset: str, phase: str) -> None:
    """Run each selected condition and compare matched example-level B minus A scores."""
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    config = load_config()
    settings = load_settings()
    cohort = Path(config["paths"]["data_processed"]) / "xai/full_v1" / dataset
    output = settings.results_dir / "large/bilstm_ab_test" / dataset
    selected = FAST if phase == "fast" else SLOW
    contrasts = []
    for condition in CONDITIONS:
        if condition["method"] not in selected or condition["seed"] not in (None, 101):
            continue
        jobs = {}
        for architecture in ("a", "b"):
            checkpoint = settings.models[f"bilstm_{dataset}_{architecture}_fasttext"].path
            assert checkpoint is not None
            print(f"{dataset} {architecture.upper()} {condition['id']}", flush=True)
            request = EvaluationRequest(
                dataset_id=dataset,
                family="bilstm",
                checkpoint=checkpoint,
                training_manifest=checkpoint.parent / "manifest.json",
                cohort_directory=cohort,
                cohort_split="slow",
                method=condition["method"],
                method_seed=condition["seed"],
                occlusion_mode=condition.get("mode", "delete"),
                lime_samples=500,
                shap_max_evals=2049,
            )
            summary = run_explanations(
                PROJECT_ROOT, output, config, request, device=torch.device("cpu")
            )
            jobs[architecture] = load_published_job(
                output / "experiments" / summary["experiment_id"]
            )

        a, b = jobs["a"], jobs["b"]
        if (
            len(a.examples) != 250
            or set(a.examples) != set(b.examples)
            or set(a.scores) != set(b.scores)
            or any(
                a.definition["parameters"][key] != b.definition["parameters"][key]
                for key in ("metrics", "method_options", "cohort_files", "runtime")
            )
            or a.definition["training_seed"] != 42
            or b.definition["training_seed"] != 42
            or any(
                a.examples[i][key] != b.examples[i][key]
                for i in a.examples
                for key in ("input_sha256", "label")
            )
        ):
            raise ValueError("A/B jobs do not cover the same test inputs and evaluation settings")
        for removal, k, metric in sorted(a.scores):
            a_scores = a.scores[removal, k, metric]
            b_scores = b.scores[removal, k, metric]
            contrasts.append(
                {
                    "condition": condition["id"],
                    "removal": removal,
                    "k_percent": k,
                    "metric": metric,
                    "a_mean": sum(a_scores.values()) / len(a_scores),
                    "b_mean": sum(b_scores.values()) / len(b_scores),
                    "b_minus_a": paired_mean_difference(b_scores, a_scores),
                    "a_experiment_id": a.definition["experiment_id"],
                    "b_experiment_id": b.definition["experiment_id"],
                }
            )
    destination = output / f"{phase}_paired.json"
    _write_json(destination, {"dataset": dataset, "training_seed": 42, "contrasts": contrasts})
    print(destination, flush=True)


def main() -> None:
    """Run the requested tranche on SNLI or CDSC-E."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--phase", choices=("fast", "slow"), default="fast")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    evaluate(args.dataset, args.phase)


if __name__ == "__main__":
    main()
