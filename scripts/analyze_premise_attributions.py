"""Join Transformer attributions and premise swaps on the common NLI test cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from api.settings import load_settings
from baselines.tfidf_lr import TfidfLogRegBaseline
from common.config import PROJECT_ROOT, load_config
from common.interface import Explanation, TokenAttribution
from common.runs import ExperimentRun
from data_io.explain_subsets import load_explain_subsets
from eval.artifacts import hypothesis_mass, hypothesis_word_agreement
from eval.explanation_store import digest
from eval.published_jobs import load_published_job
from eval.xai_figure_data import fingerprint
from eval.xai_plan import plan_jobs, task_key

MODELS = {"snli": "distilbert_snli", "cdsc_e": "herbert_cdsc_e"}


def analyze(dataset: str, *, training_seed: int = 42, compare_words: bool = False) -> Path:
    """Validate both publications and save matched records and method summaries."""
    if compare_words and training_seed != 42:
        raise ValueError("The hypothesis-only word comparison uses the seed-42 reference")
    root = PROJECT_ROOT
    config = load_config()
    settings = load_settings()
    model_id = MODELS[dataset]
    if training_seed != 42:
        model_id += f"_seed{training_seed}"
    checkpoint = settings.models[model_id].path
    assert checkpoint is not None

    results = settings.results_dir
    swaps_dir = results / "large/premise_sensitivity" / dataset
    if training_seed != 42:
        swaps_dir /= f"seed{training_seed}"
    swaps_manifest = swaps_dir / "premise_sensitivity_run.json"
    swaps_file = swaps_dir / "records.csv"
    swaps = json.loads(swaps_manifest.read_text())
    options = swaps["config"]["premise_sensitivity"]
    if (
        swaps["status"] != "completed"
        or options["smoke"]
        or options["dataset"] != dataset
        or options.get("training_seed", 42) != training_seed
        or model_id not in options["models"]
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

    planned = {
        task_key(task)
        for task in plan_jobs(dataset, "all")
        if task["training_seed"] == training_seed
    }
    jobs = {}
    inputs = [swaps_manifest, swaps_file, proof_file, archive_manifest, *cohort_paths]
    for job_id in archive["job_ids"]:
        namespace = restored / "results/experiments" / job_id
        manifest = namespace / "explanation_evaluation_run.json"
        definition = json.loads(manifest.read_text())["experiment"]
        params = definition["parameters"]
        if params["cost_pilot"] or definition["training_seed"] != training_seed:
            continue
        key = (
            training_seed,
            definition["method"],
            definition["method_seed"],
            params["scope"],
            False,
        )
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
        raise ValueError(f"Missing XAI conditions for training seed {training_seed}")

    kind = "hypothesis_word_agreement" if compare_words else "premise_attributions"
    output = results / "large" / kind / dataset
    if training_seed != 42:
        output /= f"seed{training_seed}"
    options = {"dataset": dataset, "training_seed": training_seed}
    if compare_words:
        baseline_path = settings.models[f"tfidf_{dataset}_hypothesis"].path
        assert baseline_path is not None
        if fingerprint(baseline_path) != swaps["inputs"].get(str(baseline_path.relative_to(root))):
            raise ValueError("Hypothesis-only checkpoint differs from the intervention input")
        inputs.append(baseline_path)
        options["top_k"] = 3
    run_config = {**config, kind: options}
    with ExperimentRun(root, output, kind, run_config, inputs) as run:
        if compare_words:
            baseline = TfidfLogRegBaseline.load(baseline_path)
            if baseline.input_mode != "hypothesis":
                raise ValueError("Expected a hypothesis-only TF-IDF model")
            weights = {
                label: dict(baseline.class_weights(class_index=label))
                for label in baseline.label_names
            }
            hypotheses = cases.set_index("example_id").hypothesis.to_dict()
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
                tokens = [TokenAttribution(**word) for word in example["attributions"]]
                if compare_words:
                    if not target_matches:
                        raise ValueError(f"Target class differs for {example_id}")
                    condition.append(
                        {
                            "example_id": example_id,
                            "label": label,
                            "target": example["target_index"],
                            "method": method,
                            "method_seed": method_seed,
                            **hypothesis_word_agreement(
                                hypotheses[example_id],
                                tokens,
                                weights[example["target_index"]],
                                top_k=options["top_k"],
                            ),
                        }
                    )
                    continue
                mass = hypothesis_mass(
                    Explanation(
                        tokens,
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
            if compare_words:
                agreement = pd.DataFrame(condition)
                summaries.append(
                    {
                        "method": method,
                        "method_seed": method_seed,
                        "cohort_n": len(condition),
                        "overlap_n": int(agreement.overlap.notna().sum()),
                        "mean_overlap": float(agreement.overlap.mean())
                        if agreement.overlap.notna().any()
                        else None,
                        "spearman_n": int(agreement.spearman.notna().sum()),
                        "mean_spearman": float(agreement.spearman.mean())
                        if agreement.spearman.notna().any()
                        else None,
                    }
                )
                continue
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
    parser.add_argument("--training-seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument(
        "--compare-words", action="store_true", help="Compare XAI to hypothesis-only coefficients"
    )
    args = parser.parse_args()
    if args.compare_words and args.training_seed != 42:
        parser.error("--compare-words requires --training-seed 42")
    print(
        analyze(args.dataset, training_seed=args.training_seed, compare_words=args.compare_words),
        flush=True,
    )


if __name__ == "__main__":
    main()
