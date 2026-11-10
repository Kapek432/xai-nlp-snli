"""Measure the cost of BiLSTM A/B explainers on matched validation pairs."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from time import perf_counter

import pandas as pd
import torch

from common.config import PROJECT_ROOT, load_config
from common.runs import ExperimentRun
from eval.bilstm_method_comparison import CONDITIONS
from eval.explanation_runs import EvaluationRequest, _explain
from eval.faithfulness import evaluate_faithfulness
from neural.bilstm import BiLSTMPredictProba
from neural.bilstm_ig_validation import fingerprint
from scripts.validate_bilstm_ig_expansion import BASE_PATH, DATASETS, OUT, load_plan

CONDITIONS_101 = [condition for condition in CONDITIONS if condition["seed"] in (None, 101)]


def benchmark(dataset: str) -> None:
    """Publish separate explanation and perturbation times on one CPU."""
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    root = PROJECT_ROOT
    config = load_config()
    plan_path = OUT / dataset / "plan.json"
    plan = load_plan(plan_path)
    base = json.loads(BASE_PATH.read_text())
    restored = root / base["restored_root"]
    cohort = plan["base"]["cohorts"][dataset]
    examples = cohort["examples"]
    # Take six spaced positions from the frozen expansion, including its endpoints.
    cases = [examples[i * (len(examples) - 1) // 5] for i in range(6)]
    items = [tuple(case["input"]) for case in cases]
    models = {
        spec["variant"].split("--")[2]: spec
        for spec in base["models"]
        if spec["dataset"] == dataset
        and spec["seed"] == 42
        and spec["variant"].endswith("--fasttext")
    }
    if set(models) != {"a", "b"}:
        raise ValueError("Expected matched A/B fastText checkpoints")
    checkpoints = {
        architecture: restored / spec["checkpoint"] for architecture, spec in models.items()
    }
    source = restored / cohort["path"]
    if fingerprint(source) != cohort["fingerprint"]:
        raise ValueError("Validation split differs from the frozen cohort")
    for architecture, path in checkpoints.items():
        if fingerprint(path) != models[architecture]["checkpoint_fingerprint"]:
            raise ValueError(f"Checkpoint differs for architecture {architecture}")

    kind = "bilstm_xai_cost"
    output = root / "results/large" / kind / dataset
    settings = {
        "dataset": dataset,
        "device": "cpu",
        "torch_threads": 4,
        "training_seed": 42,
        "method_seed": 101,
        "conditions": CONDITIONS_101,
        "examples": [case["example_id"] for case in cases],
        "batch_size": 32,
        "ig_steps": 50,
        "ig_backend": "captum",
        "k_percents": [1, 5, 10, 20, 50],
        "removals": ["delete", "mask"],
    }
    with ExperimentRun(
        root,
        output,
        kind,
        {**config, kind: settings},
        [BASE_PATH, plan_path, source, *checkpoints.values()],
    ) as run:
        rows = []
        for architecture in ("a", "b"):
            spec = models[architecture]
            checkpoint = checkpoints[architecture]
            model = BiLSTMPredictProba.load(checkpoint, device=torch.device("cpu"))
            if (
                model.run_id != spec["run_id"]
                or model.dataset_id != dataset
                or model.model.architecture != architecture
            ):
                raise ValueError("Checkpoint metadata differs from the benchmark plan")
            targets = model.predict_proba(items).argmax(axis=1).tolist()
            for condition in CONDITIONS_101:
                print(f"{dataset} {architecture.upper()} {condition['id']}", flush=True)
                request = EvaluationRequest(
                    dataset_id=dataset,
                    family="bilstm",
                    checkpoint=checkpoint,
                    training_manifest=checkpoint.parent / "manifest.json",
                    cohort_directory=source.parent,
                    method=condition["method"],
                    method_seed=condition["seed"],
                    ig_steps=settings["ig_steps"],
                    batch_size=settings["batch_size"],
                    occlusion_mode=condition.get("mode", "delete"),
                    lime_samples=500,
                    shap_max_evals=2049,
                )
                for case, item, target in zip(cases, items, targets, strict=True):
                    case_request = replace(request, target=target)
                    started = perf_counter()
                    explanation = _explain(model, item, request=case_request, marker="<unk>")
                    explain_seconds = perf_counter() - started
                    if explanation.metadata["target_index"] != target:
                        raise ValueError("Explanation targets a different class")
                    started = perf_counter()
                    for removal in request.removals:
                        evaluate_faithfulness(
                            model,
                            [item],
                            [explanation],
                            k_percents=list(request.k_percents),
                            removal=removal,
                            mask_token="<unk>" if removal == "mask" else None,
                            ranking=request.ranking,
                            batch_size=request.batch_size,
                        )
                    rows.append(
                        {
                            "example_id": case["example_id"],
                            "raw_token_count": case["raw_token_count"],
                            "architecture": architecture,
                            "condition": condition["id"],
                            "target": target,
                            "explanation_seconds": explain_seconds,
                            "comp_suff_seconds": perf_counter() - started,
                        }
                    )

        records = pd.DataFrame(rows)
        summary = (
            records.groupby(["architecture", "condition"])
            .agg(
                n=("example_id", "size"),
                explanation_seconds_mean=("explanation_seconds", "mean"),
                comp_suff_seconds_mean=("comp_suff_seconds", "mean"),
            )
            .reset_index()
        )
        records.to_csv(run.directory / "records.csv", index=False)
        summary.to_csv(run.directory / "summary.csv", index=False)
        run.publish(
            {run.directory / name: output / name for name in ("records.csv", "summary.csv")}
        )
    print(output, flush=True)


def main() -> None:
    """Run one matched A/B benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    benchmark(parser.parse_args().dataset)


if __name__ == "__main__":
    main()
