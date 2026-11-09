"""Rebuild stage 3 report figures from the repository root.

Run with `python -m report.analysis.stage3_report_figures` after importing
the verified XAI results. The SNLI contrast requires the saved per-input
publications. No model inference is performed.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eval.explanation_statistics import compare_jobs
from eval.published_jobs import load_published_job
from eval.xai_figure_data import METHODS, STOCHASTIC, fingerprint

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {"sst2": "SST-2", "polemo2": "PolEmo2", "snli": "SNLI", "cdsc_e": "CDSC-E"}
REMOVALS = {"delete": "Usuń", "mask": "Maskuj"}
METRICS = ("comprehensiveness", "sufficiency")
LABELS = {
    "lime": "LIME",
    "shap": "SHAP",
    "ig": "IG",
    "occlusion": "Okluzja",
    "attention_rollout": "Attention rollout",
    "grad_x_input": "Gradient × wejście",
    "random": "Ranking losowy",
}
TRAINING_SEEDS = (42, 43, 44)
METHOD_SEEDS = (101, 102, 103)
K_PERCENT = 20
FIGURES = ROOT / "report/analysis/figures"


def _read_json(path):
    return json.loads(path.read_text())


def _transformer_analysis(dataset):
    if dataset == "sst2":
        proof = ROOT / "results/sst2_xai_figures_verification.json"
        evidence = _read_json(proof)
        path = ROOT / evidence["statistics_path"]
        source = fingerprint(path)
        if source["sha256"] != evidence["statistics_sha256"]:
            raise ValueError("SST-2 common-cohort statistics changed")
        return _read_json(path), {
            str(proof.relative_to(ROOT)): fingerprint(proof),
            evidence["statistics_path"]: source,
        }

    path = ROOT / f"results/{dataset}_xai_import_verification.json"
    proof = _read_json(path)
    analysis_path = ROOT / proof["analysis"]
    if (
        not proof["status"]["complete"]
        or fingerprint(analysis_path) != proof["analysis_fingerprint"]
    ):
        raise ValueError(f"Incomplete or changed XAI analysis for {dataset}")
    return _read_json(analysis_path), {
        str(path.relative_to(ROOT)): fingerprint(path),
        proof["analysis"]: proof["analysis_fingerprint"],
    }


def _leader_counts(analysis):
    jobs = {(j["training_seed"], j["method"], j["method_seed"]): j for j in analysis["jobs"]}
    expected = {
        (training_seed, method, method_seed)
        for training_seed in TRAINING_SEEDS
        for method in METHODS
        for method_seed in (METHOD_SEEDS if method in STOCHASTIC else (None,))
    }
    if (
        jobs.keys() != expected
        or len(analysis["jobs"]) != len(expected)
        or analysis["common_n"] != 250
    ):
        raise ValueError("Expected all 39 research jobs on the common 250 inputs")

    counts = {}
    for removal in REMOVALS:
        counts[removal] = {}
        for metric, best in zip(METRICS, (max, min), strict=True):
            leaders = Counter()
            for training_seed in TRAINING_SEEDS:
                for method_seed in METHOD_SEEDS:
                    means = {}
                    for method in METHODS:
                        seed = method_seed if method in STOCHASTIC else None
                        rows = jobs[training_seed, method, seed]["statistics"]
                        (point,) = (
                            row
                            for row in rows
                            if (row["removal"], row["k_percent"], row["metric"], row["n"])
                            == (removal, K_PERCENT, metric, 250)
                        )
                        means[method] = point["estimate"]
                    target = best(means.values())
                    leaders.update(
                        method for method, estimate in means.items() if estimate == target
                    )
            counts[removal][metric] = {method: leaders[method] for method in LABELS}
    return counts


def _plot_stability(counts):
    columns = [(d, r) for d in DATASETS for r in REMOVALS]
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 5.3), layout="constrained")
    for ax, metric, title in zip(
        axes, METRICS, ("Wyższe comp. jest lepsze", "Niższe suff. jest lepsze"), strict=True
    ):
        values = np.array([[counts[d][r][metric][m] for d, r in columns] for m in LABELS])
        ax.imshow(values, cmap="Blues", vmin=0, vmax=9, aspect="auto")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.set_yticks(range(len(LABELS)), LABELS.values(), fontsize=9)
        ax.set_xticks(
            range(len(columns)), [f"{DATASETS[d]}\n{REMOVALS[r]}" for d, r in columns], fontsize=8
        )
        ax.tick_params(length=0)
        for x in (1.5, 3.5, 5.5):
            ax.axvline(x, color="#687785", linewidth=0.8)
        for (y, x), n in np.ndenumerate(values):
            ax.text(x, y, str(n), ha="center", va="center", color="white" if n >= 6 else "#172b3a")
    fig.savefig(FIGURES / "xai_seed_stability.pdf")
    plt.close(fig)


def _plot_bilstm_pairs(pairs):
    embeddings = {"scratch": "od zera", "glove": "GloVe", "fasttext": "fastText"}
    fig, ax = plt.subplots(figsize=(7.1, 2.65), layout="constrained")
    rows = sorted(pairs, key=lambda row: (row["b"].startswith("cdsc_e"), row["b"]))
    labels = []
    markers = ("o", "^", "s")
    colors = ("#006699", "#964400", "#00734e")
    for y, row in enumerate(rows):
        dataset, _, _, embedding = row["b"].split("--")
        labels.append(f"{DATASETS[dataset]} / {embeddings[embedding]}")
        points = 100 * np.array(row["b_minus_a"]["f1_macro"]["seeds"])
        ax.hlines(y, min(points), max(points), color="#9aa6ad", linewidth=1.4)
        for seed, point, marker, color, offset in zip(
            TRAINING_SEEDS, points, markers, colors, (-0.15, 0, 0.15), strict=True
        ):
            ax.scatter(
                point,
                y + offset,
                marker=marker,
                color=color,
                s=36,
                label=str(seed) if y == 0 else None,
            )
        mean = 100 * row["b_minus_a"]["f1_macro"]["mean"]
        ax.scatter(mean, y, marker="|", s=110, color="#151515", label="Średnia" if y == 0 else None)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xlim(0, 30)
    ax.set_xlabel("Różnica macro-F1 (B minus A), p.p.")
    ax.grid(axis="x", alpha=0.24)
    ax.legend(loc="upper right", ncols=2, title="Seed treningu", fontsize=8)
    fig.savefig(FIGURES / "bilstm_paired_macro_f1.pdf")
    plt.close(fig)


def _snli_contrast(analysis):
    proof = _read_json(ROOT / "results/snli_xai_import_verification.json")
    experiments = ROOT / proof["restored_root"] / "results/experiments"
    jobs = []
    rows = []
    condition = ("mask", K_PERCENT, "sufficiency")
    for method in ("lime", "shap"):
        (record,) = (
            j
            for j in analysis["jobs"]
            if (j["method"], j["training_seed"], j["method_seed"]) == (method, 42, 101)
        )
        job = load_published_job(experiments / record["experiment_id"])
        if (
            set(job.examples) != set(analysis["common_ids"])
            or job.definition["checkpoint_sha256"] != record["checkpoint_sha256"]
            or job.summary["run_id"] != record["run_id"]
        ):
            raise ValueError("SNLI publication differs from the verified common-cohort analysis")
        jobs.append(job)
        (row,) = (
            s
            for s in record["statistics"]
            if (s["removal"], s["k_percent"], s["metric"]) == condition
        )
        rows.append(row)
    result = compare_jobs(*jobs, **analysis["bootstrap"])
    (interval,) = (
        r for r in result["results"] if (r["removal"], r["k_percent"], r["metric"]) == condition
    )
    if not math.isclose(
        interval["estimate"], rows[0]["estimate"] - rows[1]["estimate"], abs_tol=1e-12
    ):
        raise ValueError("Paired estimate differs from the common-cohort means")
    return {
        "dataset": "snli",
        "training_seed": 42,
        "method_seed": 101,
        "direction": "LIME minus SHAP",
        "left_experiment_id": result["left_experiment_id"],
        "right_experiment_id": result["right_experiment_id"],
        "interval": interval,
    }


def main():
    """Generate both figures and record the supporting statistics."""
    plt.switch_backend("Agg")
    counts, sources = {}, {}
    for dataset in DATASETS:
        analysis, verified_sources = _transformer_analysis(dataset)
        sources.update(verified_sources)
        counts[dataset] = _leader_counts(analysis)
        if dataset == "snli":
            contrast = _snli_contrast(analysis)
    bilstm_path = ROOT / "results/bilstm_training_comparison.json"
    bilstm = _read_json(bilstm_path)
    if bilstm["seeds"] != list(TRAINING_SEEDS):
        raise ValueError("Unexpected training seeds in the BiLSTM report")
    pairs = bilstm["paired_architectures"]
    FIGURES.mkdir(exist_ok=True)
    _plot_stability(counts)
    _plot_bilstm_pairs(pairs)
    sources[str(bilstm_path.relative_to(ROOT))] = fingerprint(bilstm_path)
    output = {
        "k_percent": K_PERCENT,
        "training_seeds": TRAINING_SEEDS,
        "method_seeds": METHOD_SEEDS,
        "leader_counts": counts,
        "snli_sufficiency_contrast": contrast,
        "sources": sources,
    }
    (ROOT / "results/stage3_report_analysis.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
