"""Join Transformer attributions and premise swaps on the common NLI test cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from api.settings import load_settings
from common.config import PROJECT_ROOT, load_config
from common.interface import Explanation, TokenAttribution
from common.runs import ExperimentRun
from data_io.explain_subsets import load_explain_subsets
from eval.artifacts import hypothesis_mass
from eval.explanation_store import digest
from eval.published_jobs import load_published_job
from eval.xai_figure_data import fingerprint
from eval.xai_plan import plan_jobs, task_key

MODELS = {"snli": "distilbert_snli", "cdsc_e": "herbert_cdsc_e"}


def analyze(dataset: str) -> Path:
    """Validate both publications and save matched records and method summaries."""
    root = PROJECT_ROOT
    config = load_config()
    settings = load_settings()
    model_id = MODELS[dataset]
    checkpoint = settings.models[model_id].path
    assert checkpoint is not None

    results = settings.results_dir
    swaps_dir = results / "large/premise_sensitivity" / dataset
    swaps_manifest = swaps_dir / "premise_sensitivity_run.json"
    swaps_file = swaps_dir / "records.csv"
    swaps = json.loads(swaps_manifest.read_text())
    options = swaps["config"]["premise_sensitivity"]
    if (
        swaps["status"] != "completed"
        or options["smoke"]
        or options["dataset"] != dataset
        or fingerprint(swaps_file) != swaps["outputs"]["records.csv"]
    ):
        raise ValueError("Expected an intact, completed premise-swap run")

    proof_file = results / f"{dataset}_xai_import_verification.json"
    proof = json.loads(proof_file.read_text())
    restored = root / proof["restored_root"]
    archive_manifest = restored / "xai_evaluation_output_manifest.json"
    archive = json.loads(archive_manifest.read_text())
    if archive["dataset_id"] != dataset or not archive["complete"]:
        raise ValueError("Expected a complete XAI import for this dataset")

    cohort = Path(config["paths"]["data_processed"]) / "xai/full_v1" / dataset
    cohort_paths = [
        cohort / name
        for name in ("manifest.json", "test_explain.parquet", "test_explain_slow.parquet")
    ]
    cohort_files = {p.name: fingerprint(p) for p in cohort_paths}
    if any(
        swaps["inputs"].get(str(p.relative_to(root))) != cohort_files[p.name] for p in cohort_paths
    ):
        raise ValueError("Cohort files differ from the intervention inputs")
    _, cases, _ = load_explain_subsets(cohort)
    expected = {
        row.example_id: (row.label, digest((row.premise, row.hypothesis)))
        for row in cases.itertuples(index=False)
    }
    swap_rows = pd.read_csv(swaps_file)
    pair_rows = swap_rows[swap_rows.model_id == model_id].set_index("example_id")
    if (
        not pair_rows.index.is_unique
        or set(pair_rows.index) != set(expected)
        or len(expected) != proof["common_n"]
    ):
        raise ValueError("Intervention IDs differ from the common test cohort")

    planned = {task_key(task) for task in plan_jobs(dataset, "all") if task["training_seed"] == 42}
    jobs = {}
    inputs = [swaps_manifest, swaps_file, proof_file, archive_manifest, *cohort_paths]
    for job_id in archive["job_ids"]:
        namespace = restored / "results/experiments" / job_id
        manifest = namespace / "explanation_evaluation_run.json"
        definition = json.loads(manifest.read_text())["experiment"]
        params = definition["parameters"]
        if params["cost_pilot"] or definition["training_seed"] != 42:
            continue
        key = (42, definition["method"], definition["method_seed"], params["scope"], False)
        if key not in planned or key in jobs:
            raise ValueError("Unexpected or duplicate XAI condition")
        if definition["variant"]["dataset_id"] != dataset or params["cohort_files"] != cohort_files:
            raise ValueError("XAI publication belongs to another dataset or cohort")
        if not params["checkpoint_files"] or any(
            swaps["inputs"].get(str((checkpoint / name).relative_to(root))) != info
            for name, info in params["checkpoint_files"].items()
        ):
            raise ValueError("XAI and intervention checkpoints differ")
        files = [namespace / name for name in (manifest.name, "summary.json", "examples.jsonl")]
        if any(
            fingerprint(p) != archive["files"][p.relative_to(restored).as_posix()] for p in files
        ):
            raise ValueError("XAI files differ from the imported archive inventory")
        jobs[key] = namespace
        inputs.extend(files)
    if set(jobs) != planned:
        raise ValueError("Missing seed-42 XAI conditions")

    output = results / "large/premise_attributions" / dataset
    run_config = {**config, "premise_attributions": {"dataset": dataset, "training_seed": 42}}
    with ExperimentRun(root, output, "premise_attributions", run_config, inputs) as run:
        records, summaries = [], []
        for key, namespace in jobs.items():
            _, method, method_seed, _, _ = key
            print(f"{dataset}: {method} (seed metody {method_seed})", flush=True)
            job = load_published_job(namespace, include_attributions=True)
            if not set(expected) <= job.examples.keys():
                raise ValueError("XAI publication is missing common cohort examples")
            condition = []
            for example_id, (label, input_hash) in expected.items():
                example = job.examples[example_id]
                swap = pair_rows.loc[example_id]
                if (example["label"], example["input_sha256"]) != (
                    label,
                    input_hash,
                ) or swap.label != label:
                    raise ValueError(f"Label or input identity mismatch for {example_id}")
                target_matches = example["target_index"] == swap.original_class
                mass = hypothesis_mass(
                    Explanation(
                        [TokenAttribution(**word) for word in example["attributions"]],
                        method,
                        model_id,
                        dataset,
                    )
                )
                row = {
                    "example_id": example_id,
                    "model_id": model_id,
                    "method": method,
                    "method_seed": method_seed,
                    "label": label,
                    "xai_target": example["target_index"],
                    "swap_target": int(swap.original_class),
                    "target_matches": bool(target_matches),
                    "hypothesis_mass": mass,
                    "delta_prem": float(swap.delta_prem),
                }
                condition.append(row)
            records.extend(condition)
            matched = [
                row
                for row in condition
                if row["target_matches"] and row["hypothesis_mass"] is not None
            ]
            group = pd.DataFrame(matched, columns=["hypothesis_mass", "delta_prem"])
            rho = None
            if group.hypothesis_mass.nunique() > 1 and group.delta_prem.nunique() > 1:
                rho = float(spearmanr(group.hypothesis_mass, group.delta_prem).statistic)
            summaries.append(
                {
                    "method": method,
                    "method_seed": method_seed,
                    "experiment_id": job.definition["experiment_id"],
                    "cohort_n": len(expected),
                    "matched_n": len(matched),
                    "class_mismatch_n": sum(not row["target_matches"] for row in condition),
                    "undefined_mass_n": sum(row["hypothesis_mass"] is None for row in condition),
                    "mean_hypothesis_mass": float(group.hypothesis_mass.mean())
                    if matched
                    else None,
                    "spearman_signed_drop": rho,
                }
            )
        pd.DataFrame(records).to_csv(run.directory / "records.csv", index=False)
        (run.directory / "summary.json").write_text(
            json.dumps(summaries, indent=2, allow_nan=False) + "\n"
        )
        run.publish(
            {run.directory / name: output / name for name in ("records.csv", "summary.json")}
        )
    return output


def main() -> None:
    """Analyze one dataset from saved run and XAI artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=MODELS)
    print(analyze(parser.parse_args().dataset), flush=True)


if __name__ == "__main__":
    main()
