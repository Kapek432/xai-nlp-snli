"""Evaluate one local checkpoint/method/seed on an immutable XAI cohort, with resume."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import load_config
from common.tasks import DATASETS
from eval.explanation_runs import EvaluationRequest, run_explanations


def main(argv: list[str] | None = None) -> dict:
    """Run a declared job or verify and reuse its committed result.

    Args:
        argv: Optional command-line options; no remote model download is performed.

    Returns:
        Verified job summary, also printed as a compact status line.
    """
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=list(DATASETS))
    parser.add_argument("--family", required=True, choices=["bilstm", "distilbert", "herbert"])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--training-manifest", required=True, type=Path)
    parser.add_argument(
        "--cohort", type=Path, help="Defaults to configured explain_subsets/dataset"
    )
    parser.add_argument("--split", choices=["full", "slow"], default="full")
    parser.add_argument(
        "--method",
        required=True,
        choices=["random", "occlusion", "ig", "grad_x_input", "lime", "shap", "attention_rollout"],
    )
    parser.add_argument(
        "--method-seed", type=int, help="Required for random/LIME/SHAP: 101/102/103"
    )
    parser.add_argument("--target", type=int, help="Default: original prediction per example")
    parser.add_argument(
        "--k", nargs="+", type=float, default=config["eval"]["faithfulness"]["k_percents"]
    )
    parser.add_argument(
        "--removals", nargs="+", choices=["delete", "mask"], default=["delete", "mask"]
    )
    parser.add_argument("--ranking", choices=["signed", "absolute"], default="signed")
    parser.add_argument(
        "--mask-token", help="Default: model UNK for BiLSTM, native mask for transformers"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=config["explain"]["ig"]["n_steps"])
    parser.add_argument(
        "--ig-backend", choices=["own", "captum"], default=config["explain"]["ig"]["backend"]
    )
    parser.add_argument("--ig-score", choices=["logit", "probability"], default="logit")
    parser.add_argument("--aggregation", choices=["sum", "mean", "max"], default="sum")
    parser.add_argument("--occlusion-mode", choices=["delete", "mask"], default="delete")
    parser.add_argument("--grad-score", choices=["logit", "probability"], default="logit")
    parser.add_argument(
        "--lime-samples", type=int, default=config["explain"]["lime"]["num_samples"]
    )
    parser.add_argument("--lime-kernel-width", type=float, default=25.0)
    parser.add_argument("--lime-alpha", type=float, default=1.0)
    parser.add_argument("--lime-mode", choices=["delete", "mask"], default="delete")
    parser.add_argument(
        "--shap-max-evals",
        type=int,
        default=config["explain"]["shap"]["max_evals"],
        help="Coalition budget per example; requires at least 2*visible_words+1",
    )
    parser.add_argument("--shap-mode", choices=["delete", "mask"], default="delete")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument(
        "--cost-pilot",
        action="store_true",
        help="Measure validation length ranks on CPU; requires --diagnostic --limit",
    )
    parser.add_argument(
        "--torch-threads", type=int, help="CPU intra-op threads for cost pilot only (default 4)"
    )
    parser.add_argument("--limit", type=int, help="Only allowed together with --diagnostic")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--results-dir", type=Path, default=Path(config["paths"]["results"]))
    args = parser.parse_args(argv)
    if args.torch_threads is not None and (not args.cost_pilot or args.torch_threads < 1):
        parser.error("--torch-threads requires cost pilot and a positive value")
    if args.cost_pilot:
        torch.set_num_threads(args.torch_threads or 4)
    request = EvaluationRequest(
        dataset_id=args.dataset,
        family=args.family,
        checkpoint=args.checkpoint.resolve(),
        training_manifest=args.training_manifest.resolve(),
        cohort_directory=(
            args.cohort
            or (
                ROOT / "data/processed" / args.dataset
                if args.cost_pilot
                else Path(config["paths"]["explain_subsets"]) / args.dataset
            )
        ).resolve(),
        method=args.method,
        method_seed=args.method_seed,
        cohort_split=args.split,
        diagnostic=args.diagnostic,
        cost_pilot=args.cost_pilot,
        limit=args.limit,
        target=args.target,
        k_percents=tuple(args.k),
        removals=tuple(args.removals),
        ranking=args.ranking,
        mask_token=args.mask_token,
        batch_size=args.batch_size,
        ig_steps=args.steps,
        ig_backend=args.ig_backend,
        ig_score=args.ig_score,
        aggregation=args.aggregation,
        occlusion_mode=args.occlusion_mode,
        grad_score=args.grad_score,
        lime_samples=args.lime_samples,
        lime_kernel_width=args.lime_kernel_width,
        lime_ridge_alpha=args.lime_alpha,
        lime_mode=args.lime_mode,
        shap_max_evals=args.shap_max_evals,
        shap_mode=args.shap_mode,
    )
    summary = run_explanations(
        ROOT,
        args.results_dir,
        config,
        request,
        device=torch.device(args.device),
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "experiment_id",
                    "run_id",
                    "scope",
                    "evaluated_n",
                    "cohort_n",
                    "complete",
                    "cohort_complete",
                )
            }
        )
    )
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
