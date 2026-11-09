"""Run NLI premise swaps on the versioned common XAI cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from api.registry import ModelRegistry
from api.settings import load_settings
from common.config import PROJECT_ROOT, load_config
from common.runs import ExperimentRun
from data_io.explain_subsets import load_explain_subsets
from eval.artifacts import evaluate_premise_swaps
from eval.xai_figure_data import fingerprint

MODELS = {
    "snli": (
        "tfidf_snli_hypothesis",
        "tfidf_snli_pair",
        "bilstm_snli_a_fasttext",
        "bilstm_snli_b_fasttext",
        "distilbert_snli",
    ),
    "cdsc_e": (
        "tfidf_cdsc_e_hypothesis",
        "tfidf_cdsc_e_pair",
        "bilstm_cdsc_e_a_fasttext",
        "bilstm_cdsc_e_b_fasttext",
        "herbert_cdsc_e",
    ),
}


def main() -> None:
    """Save per-example drops, summaries by original gold class and run provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=MODELS)
    parser.add_argument("--training-seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--limit", type=int, help="Use a random subset for a smoke run")
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = load_config()
    settings = load_settings()
    cohort = Path(config["paths"]["data_processed"]) / "xai/full_v1" / args.dataset
    pool, cases, _ = load_explain_subsets(cohort)
    seed, swaps, batch_size = config["seed"], 5, 32
    if args.limit is not None:
        if not 1 <= args.limit < len(cases):
            parser.error(f"--limit must be between 1 and {len(cases) - 1}")
        cases = cases.iloc[
            sorted(np.random.default_rng(seed).choice(len(cases), args.limit, replace=False))
        ]

    model_ids = MODELS[args.dataset]
    if args.training_seed != 42:
        model_ids = (f"{model_ids[-1]}_seed{args.training_seed}",)
    registry = ModelRegistry(settings.models)
    cohort_files = [
        cohort / name
        for name in ("manifest.json", "test_explain.parquet", "test_explain_slow.parquet")
    ]
    inputs = cohort_files.copy()
    for model_id in model_ids:
        path = settings.models[model_id].path
        if path is None or not registry.is_available(model_id):
            parser.error(f"Missing checkpoint for {model_id}")
        inputs.extend(
            sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
        )

    kind = "premise_sensitivity_smoke" if args.limit is not None else "premise_sensitivity"
    output = settings.results_dir / "large" / kind / args.dataset
    if args.training_seed != 42:
        reference = output / "premise_sensitivity_run.json"
        original = json.loads(reference.read_text())
        protocol = original["config"]["premise_sensitivity"]
        if (
            original["status"] != "completed"
            or protocol["dataset"] != args.dataset
            or protocol["examples"] != len(cases)
            or protocol["replacement_count"] != swaps
            or protocol["smoke"] != (args.limit is not None)
            or original["config"]["seed"] != seed
            or any(
                original["inputs"].get(str(path.relative_to(PROJECT_ROOT))) != fingerprint(path)
                for path in cohort_files
            )
        ):
            raise ValueError("Premise swap protocol differs from the seed-42 reference")
        inputs.append(reference)
        output /= f"seed{args.training_seed}"
    run_config = {
        **config,
        "premise_sensitivity": {
            "dataset": args.dataset,
            "training_seed": args.training_seed,
            "models": list(model_ids),
            "examples": len(cases),
            "replacement_count": swaps,
            "batch_size": batch_size,
            "device": "cpu",
            "smoke": args.limit is not None,
        },
    }
    with ExperimentRun(PROJECT_ROOT, output, kind, run_config, inputs) as run:
        rows = []
        for model_id in model_ids:
            print(f"{args.dataset}: {model_id} ({len(cases)} par, {swaps} podmian)", flush=True)
            measurements = evaluate_premise_swaps(
                registry.get(model_id),
                cases.premise.tolist(),
                cases.hypothesis.tolist(),
                replacement_pool=pool.premise.tolist(),
                n_random_premises=swaps,
                seed=seed,
                batch_size=batch_size,
            )
            drops = [row.delta_prem for row in measurements]
            if settings.models[model_id].hypothesis_only and not np.allclose(drops, 0, atol=1e-7):
                raise RuntimeError(f"Premise swap affected the hypothesis-only control: {model_id}")
            rows.append(
                cases[["example_id", "label"]].assign(
                    model_id=model_id,
                    original_class=[row.original_class for row in measurements],
                    original_probability=[row.original_probability for row in measurements],
                    delta_prem=drops,
                )
            )

        records = pd.concat(rows, ignore_index=True)
        summary = records.groupby(["model_id", "label"]).delta_prem.agg(["size", "mean"])
        summary = summary.reset_index().rename(columns={"size": "n", "mean": "mean_delta_prem"})
        records.to_csv(run.directory / "records.csv", index=False)
        (run.directory / "summary.json").write_text(
            json.dumps(summary.to_dict(orient="records"), indent=2) + "\n"
        )
        run.publish(
            {run.directory / name: output / name for name in ("records.csv", "summary.json")}
        )
    print(output, flush=True)


if __name__ == "__main__":
    main()
