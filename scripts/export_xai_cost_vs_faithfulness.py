"""Join verified Transformer validation timings with held-out faithfulness estimates."""

from __future__ import annotations

import csv
import json
import math

from common.config import PROJECT_ROOT
from eval.explanation_store import digest
from eval.published_jobs import load_published_job
from eval.xai_figure_data import METHODS, STOCHASTIC, fingerprint
from scripts.export_web_faithfulness import DATASETS, _load_source


def _dataset_rows(dataset: str) -> list[dict]:
    root = PROJECT_ROOT
    proof = json.loads((root / f"results/{dataset}_xai_import_verification.json").read_text())
    restored = root / proof.get("restored_root", ".")
    archive_path = restored / "xai_evaluation_output_manifest.json"
    if dataset == "sst2":
        archive_path = root / proof["provenance_directory"] / archive_path.name
    archive = json.loads(archive_path.read_text())
    if dataset == "sst2" and digest(archive) != proof["output_manifest_sha256"]:
        raise ValueError("SST-2 output manifest differs from its verified import")
    runtime = archive["runtime"]
    if (
        not proof["status"]["complete"]
        or not archive["complete"]
        or archive["dataset_id"] != dataset
        or runtime != proof["status"]["runtime"]
        or runtime["device_name"] != "Tesla T4"
    ):
        raise ValueError(f"Unexpected timing source for {dataset}")

    publications = {}
    for experiment_id in archive["job_ids"]:
        directory = restored / "results/experiments" / experiment_id
        path = directory / "explanation_evaluation_run.json"
        manifest = json.loads(path.read_text())
        definition = manifest["experiment"]
        method = definition["method"]
        seed = 101 if method in STOCHASTIC else None
        if definition["training_seed"] != 42 or definition["method_seed"] != seed:
            continue
        params = definition["parameters"]
        key = (method, bool(params["cost_pilot"]))
        if (
            key in publications
            or fingerprint(path) != archive["files"][path.relative_to(restored).as_posix()]
            or definition["experiment_id"] != experiment_id
            or definition["variant"]["dataset_id"] != dataset
            or params["runtime"] != runtime
        ):
            raise ValueError(f"Unexpected publication for {dataset} {method}")
        publications[key] = (directory, definition)

    quality, _ = _load_source(dataset)
    if quality["common_n"] != 250:
        raise ValueError(f"Unexpected quality cohort size for {dataset}")
    quality_jobs = {job["experiment_id"]: job for job in quality["jobs"]}
    shared_pilot_inputs = None
    rows = []
    for method in METHODS:
        pilot_dir, pilot_definition = publications[method, True]
        _, research = publications[method, False]
        if pilot_definition["checkpoint_sha256"] != research["checkpoint_sha256"] or any(
            pilot_definition["parameters"][key] != research["parameters"][key]
            for key in ("method_options", "metrics")
        ):
            raise ValueError(f"Cost and quality settings differ for {dataset} {method}")
        pilot = load_published_job(pilot_dir)
        pilot_inputs = {key: value["input_sha256"] for key, value in pilot.examples.items()}
        if shared_pilot_inputs is None:
            shared_pilot_inputs = pilot_inputs
        cost = pilot.summary["cost_profile"]
        if (
            pilot.summary["purpose"] != "cost_pilot"
            or pilot_inputs != shared_pilot_inputs
            or len(pilot_inputs) != cost["example_n"]
            or len(pilot_inputs) != 10
        ):
            raise ValueError(f"Unexpected timing cohort for {dataset} {method}")
        times = [cost[key] / 10 for key in ("explanation_seconds_total", "metrics_seconds_total")]
        if not all(math.isfinite(value) and value >= 0 for value in times):
            raise ValueError(f"Invalid timings for {dataset} {method}")

        quality_job = quality_jobs[research["experiment_id"]]
        points = {
            (point["metric"], point["removal"]): point["estimate"]
            for point in quality_job["statistics"]
            if point["k_percent"] == 20 and point["n"] == 250
        }
        rows.append(
            {
                "dataset": dataset,
                "method": method,
                "training_seed": 42,
                "method_seed": research["method_seed"],
                "device": runtime["device_name"],
                "validation_n": 10,
                "test_n": 250,
                "explanation_seconds_mean": round(times[0], 6),
                "comp_suff_grid_seconds_mean": round(times[1], 6),
                "comp_delete_20": points["comprehensiveness", "delete"],
                "suff_delete_20": points["sufficiency", "delete"],
                "comp_mask_20": points["comprehensiveness", "mask"],
                "suff_mask_20": points["sufficiency", "mask"],
                "timing_experiment_id": pilot_definition["experiment_id"],
                "faithfulness_experiment_id": research["experiment_id"],
            }
        )
    return rows


def main() -> None:
    """Write the reproducible cost and faithfulness comparison table."""
    rows = [row for dataset in DATASETS for row in _dataset_rows(dataset)]
    path = PROJECT_ROOT / "results/xai_cost_vs_faithfulness.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
