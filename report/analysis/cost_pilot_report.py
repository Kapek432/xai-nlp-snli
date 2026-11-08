"""Verify and redraw the completed validation cost pilot; run from any directory."""

# ruff: noqa: E402
import hashlib
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.explanation_store import digest
from eval.published_jobs import load_published_job
from scripts.package_colab_stage3 import _history_files

root = ROOT
path = root / "results/cost_pilot_summary.json"
suite = json.loads(path.read_text())
assert suite["complete"] and len(suite["jobs"]) == suite["expected_jobs"] == 28
datasets = ["sst2", "snli", "polemo2", "cdsc_e"]
methods = ["random", "grad_x_input", "attention_rollout", "occlusion", "ig", "lime", "shap"]
labels = {
    "random": "Random",
    "grad_x_input": "Gradient × input",
    "attention_rollout": "Rollout",
    "occlusion": "Occlusion",
    "ig": "IG (50)",
    "lime": "LIME (500)",
    "shap": "SHAP (2049)",
}
rows = {}
ids = {}
details = []
records_n = 0
for entry in suite["jobs"]:
    ns = Path(entry["namespace"])
    job = load_published_job(ns)
    manifest = json.loads((ns / "explanation_evaluation_run.json").read_text())
    _history_files(ns / "runs" / entry["run_id"], manifest)
    values = [json.loads(line) for line in (ns / "examples.jsonl").read_text().splitlines()]
    dataset, method = entry["dataset_id"], entry["method"]
    assert job.summary["purpose"] == "cost_pilot" and job.summary["training_seed"] == 42
    parameters = job.definition["parameters"]
    assert digest(parameters["implementation"]) == suite["implementation_sha256"]
    assert parameters["metrics"]["k_percents"] == [1, 5, 10, 20, 50]
    assert parameters["metrics"]["removals"] == ["delete", "mask"]
    assert parameters["metrics"]["batch_size"] == 8
    assert parameters["cost_pilot"]["torch_threads"] == 4
    options = parameters["method_options"]
    if method == "ig":
        assert options["n_steps"] == 50 and options["backend"] == "captum"
    if method == "lime":
        assert (
            options["num_samples"] == 500
            and options["kernel_width"] == 25
            and options["ridge_alpha"] == 1
        )
    if method == "shap":
        assert options["max_evals"] == 2049
    assert len(values) == 10 and job.summary["cohort_complete"] is False
    this_ids = [v["example_id"] for v in values]
    ids.setdefault(dataset, this_ids)
    assert this_ids == ids[dataset]
    assert all(":val-cost:" in value for value in this_ids)
    rows[dataset, method] = values
    records_n += sum(len(v["records"]) for v in values)
    times = [v["cost_measurement"]["explanation_seconds"] for v in values]
    metric_times = [v["cost_measurement"]["metrics_seconds"] for v in values]
    details.append(
        {
            "dataset_id": dataset,
            "method": method,
            "experiment_id": entry["experiment_id"],
            "run_id": entry["run_id"],
            "example_n": 10,
            "checkpoint_sha256": job.summary["checkpoint_sha256"],
            "training_run_id": job.summary["training_run_id"],
            "method_options": parameters["method_options"],
            "explanation_seconds": {
                "median": statistics.median(times),
                "min": min(times),
                "max": max(times),
                "total": sum(times),
            },
            "metrics_seconds": {
                "median": statistics.median(metric_times),
                "min": min(metric_times),
                "max": max(metric_times),
                "total": sum(metric_times),
            },
            "raw_word_counts": [v["pilot_word_count"] for v in values],
            "visible_word_counts": [len(v["explanation"]["attributions"]) for v in values],
            "truncated": [
                v["explanation"]["metadata"]["input_coverage"]["truncated"] for v in values
            ],
            "unique_model_queries": [
                v["explanation"]["metadata"].get("unique_model_queries") for v in values
            ],
            "shap_permutation_cycles": [
                v["explanation"]["metadata"].get("permutation_cycles") for v in values
            ],
            "max_process_lifetime_peak_rss_bytes": max(
                v["cost_measurement"]["process_peak_rss_bytes"] for v in values
            ),
            "measurement_invocations_n": entry["cost_profile"]["measurement_invocations_n"],
            "example_ids": this_ids,
        }
    )
assert records_n == 2800
assert len(rows) == 28 and all(len(ids[d]) == 10 for d in datasets)
figdir = root / "results/figures/cost_pilot"
figdir.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "figure.dpi": 150,
        "savefig.dpi": 200,
    }
)
colors = dict(zip(methods, plt.get_cmap("tab10").colors[:7], strict=True))
titles = {
    "sst2": "SST-2 / DistilBERT",
    "snli": "SNLI / DistilBERT",
    "polemo2": "PolEmo2 / HerBERT",
    "cdsc_e": "CDSC-E / HerBERT",
}
files = []
for field, title, filename in [
    ("explanation_seconds", "Czas wyjaśnienia na CPU", "explanation_cost"),
    ("metrics_seconds", "Czas comp/suff: 5 wartości k × delete/mask", "faithfulness_cost"),
]:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, dataset in zip(axes.flat, datasets, strict=True):
        for method in methods:
            values = rows[dataset, method]
            x = [len(v["explanation"]["attributions"]) for v in values]
            y = [v["cost_measurement"][field] for v in values]
            ax.scatter(x, y, s=20, alpha=0.85, color=colors[method], label=labels[method])
        ax.set_title(titles[dataset])
        ax.set_xlabel("Widoczne wystąpienia słów [liczba]")
        ax.set_ylabel("Czas [s], skala logarytmiczna")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.2)
    handles, legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, legend, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.035)
    )
    fig.suptitle(title + " / Apple M1 Pro / seed 42 / 4 wątki intra-op", fontsize=13)
    fig.text(
        0.5,
        0.01,
        "Źródło: cost_pilot_summary.json; 10 celowo wybranych rang długości val na zbiór. "
        "Pierwsze wywołanie metody obejmuje jej inicjalizację.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    for suffix in ["png", "pdf"]:
        out = figdir / (filename + "." + suffix)
        fig.savefig(out)
        files.append(out)
    plt.close(fig)
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, dataset in zip(axes.flat, datasets, strict=True):
    memory = [
        next(d for d in details if d["dataset_id"] == dataset and d["method"] == method)[
            "max_process_lifetime_peak_rss_bytes"
        ]
        / 1024**2
        for method in methods
    ]
    ax.barh([labels[m] for m in methods], memory, color="slategray")
    ax.invert_yaxis()
    ax.set_xlabel("Szczyt RSS całego procesu [MiB]")
    ax.set_ylabel("Metoda")
    ax.set_title(titles[dataset])
    ax.grid(axis="x", alpha=0.2)
fig.suptitle("Pamięć izolowanych procesów CPU / seed treningu 42", fontsize=13)
fig.text(
    0.5,
    0.015,
    "Źródło: cost_pilot_summary.json. Lifetime high-water obejmuje interpreter, "
    "importy, ładowanie modelu i pomiary; nie jest wyłączną alokacją metody.",
    ha="center",
    fontsize=8,
)
fig.tight_layout(rect=(0, 0.05, 1, 0.95))
for suffix in ["png", "pdf"]:
    out = figdir / ("process_memory." + suffix)
    fig.savefig(out)
    files.append(out)
plt.close(fig)
proof = {
    "scope": "validation_length_cost_pilot_not_full_test_or_quality_evaluation",
    "complete_jobs": 28,
    "example_measurements_n": 280,
    "unique_validation_inputs_n": 40,
    "faithfulness_record_n": records_n,
    "same_ids_across_methods_verified": True,
    "training_seed": 42,
    "stochastic_method_seed": 101,
    "device": "cpu",
    "torch_threads": 4,
    "suite_path": str(path.relative_to(root)),
    "suite_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "implementation_sha256": suite["implementation_sha256"],
    "report_source": {
        "path": str(Path(__file__).resolve().relative_to(root)),
        "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    },
    "hardware_observed": {
        "cpu": "Apple M1 Pro",
        "physical_cpu_n": 10,
        "logical_cpu_n": 10,
        "ram_bytes": 17179869184,
        "torch_intraop_threads": 4,
    },
    "details": details,
    "figures": {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    },
}
(root / "results/cost_pilot_verification.json").write_text(
    json.dumps(proof, ensure_ascii=False, indent=2) + "\n"
)
print("Verified 28 jobs / 280 measurements / 2800 metrics; saved six scientific figure files")
