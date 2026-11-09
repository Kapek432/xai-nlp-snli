"""Export the verified common-cohort XAI results used by the web dashboard.

Run from the repository root with python -m scripts.export_web_faithfulness.
Only saved aggregate results are read, with no model inference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from eval.xai_figure_data import METHODS, STOCHASTIC, fingerprint

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "sst2": ("SST-2", "DistilBERT"),
    "snli": ("SNLI", "DistilBERT"),
    "polemo2": ("PolEmo2.0-IN", "HerBERT"),
    "cdsc_e": ("CDSC-E", "HerBERT"),
}
EXPECTED_POINTS = {
    (removal, k, metric)
    for removal in ("delete", "mask")
    for k in (1, 5, 10, 20, 50)
    for metric in ("comprehensiveness", "sufficiency")
}
EXPECTED_JOBS = {
    (training, method, seed)
    for training in (42, 43, 44)
    for method in METHODS
    for seed in ((101, 102, 103) if method in STOCHASTIC else (None,))
}


def _load_source(dataset):
    if dataset == "sst2":
        proof = json.loads((ROOT / "results/sst2_xai_figures_verification.json").read_text())
        path = ROOT / proof["statistics_path"]
        expected = proof["statistics_sha256"]
    else:
        proof = json.loads((ROOT / f"results/{dataset}_xai_import_verification.json").read_text())
        if not proof["status"]["complete"]:
            raise ValueError(f"Incomplete results for {dataset}")
        path = ROOT / proof["analysis"]
        expected = proof["analysis_fingerprint"]["sha256"]
    if fingerprint(path)["sha256"] != expected:
        raise ValueError(f"Source SHA-256 mismatch for {dataset}")
    return json.loads(path.read_text()), {"path": str(path.relative_to(ROOT)), "sha256": expected}


def _export_job(job):
    points = []
    for row in job["statistics"]:
        removal, k, metric = (row[key] for key in ("removal", "k_percent", "metric"))
        estimate, lower, upper = (row[key] for key in ("estimate", "lower", "upper"))
        if (
            row["n"] != 250
            or row["confidence"] != 0.95
            or row["n_resamples"] != 1000
            or not all(math.isfinite(value) for value in (lower, estimate, upper))
            or lower > upper
        ):
            raise ValueError("Unexpected common-cohort statistics")
        points.append(
            dict(
                removal=removal,
                k=k,
                metric=metric,
                estimate=estimate,
                lower=lower,
                upper=upper,
            )
        )
    if (
        len(points) != len(EXPECTED_POINTS)
        or {(p["removal"], p["k"], p["metric"]) for p in points} != EXPECTED_POINTS
    ):
        raise ValueError("Incomplete metric grid")
    return {
        **{key: job[key] for key in ("training_seed", "method", "method_seed")},
        "points": points,
    }


def main():
    """Validate all saved runs and write the dashboard's static data."""
    datasets = []
    for dataset, (title, model) in DATASETS.items():
        data, source = _load_source(dataset)
        jobs = [_export_job(job) for job in data["jobs"]]
        if (
            data["common_n"] != 250
            or len(jobs) != len(EXPECTED_JOBS)
            or {(j["training_seed"], j["method"], j["method_seed"]) for j in jobs} != EXPECTED_JOBS
        ):
            raise ValueError(f"Unexpected common-cohort run matrix for {dataset}")
        datasets.append(
            dict(id=dataset, title=title, model=model, n=data["common_n"], source=source, jobs=jobs)
        )
    target = ROOT / "web/public/xai-faithfulness.json"
    target.write_text(
        "[\n"
        + ",\n".join(json.dumps(d, ensure_ascii=False, separators=(",", ":")) for d in datasets)
        + "\n]\n"
    )


if __name__ == "__main__":
    main()
