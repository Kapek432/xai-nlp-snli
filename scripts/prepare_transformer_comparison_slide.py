"""Prepare a descriptive test-score comparison without training or model selection."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "report/prezentacje/spotkanie3"
DATASETS = ["sst2", "snli", "polemo2", "cdsc_e"]
NAMES = {"sst2": "SST-2", "snli": "SNLI", "polemo2": "PolEmo2-IN", "cdsc_e": "CDSC-E"}
METRIC_FILES = [
    "baseline_metrics.csv",
    "bilstm_metrics.csv",
    "en_majority_metrics.csv",
    "polemo2_baseline_metrics.csv",
    "cdsc_e_baseline_metrics.csv",
    "polemo2_bilstm_metrics.csv",
    "cdsc_e_bilstm_metrics.csv",
]


def _fingerprint(path):
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size": path.stat().st_size}


def _percent(value):
    return f"{value:.2f}".replace(".", ",")


def main():
    """Check saved metrics and plot the highest reported non-transformer macro-F1."""
    sources = {}

    def load(name):
        path = ROOT / name
        sources[name] = _fingerprint(path)
        return json.loads(path.read_text())

    bilstm = load("results/bilstm_training_comparison.json")
    transformer = load("results/transformer_training_archives_verification.json")
    imported = load("results/transformer_training_local_import.json")
    assert (
        imported["verification_report_sha256"]
        == sources["results/transformer_training_archives_verification.json"]["sha256"]
    )
    baselines = {d: [] for d in DATASETS}
    for name in METRIC_FILES:
        path = ROOT / "results" / name
        sources[str(path.relative_to(ROOT))] = _fingerprint(path)
        for record in csv.DictReader(path.read_text().splitlines()):
            if record["split"] != "test":
                continue
            dataset = record.get("dataset_id") or next(
                d for d in DATASETS if record["model"].startswith(d)
            )
            baselines[dataset].append(
                {
                    "model": record["model"],
                    "f1_macro": float(record["f1_macro"]),
                    "n": int(record["n"]),
                    "source": str(path.relative_to(ROOT)),
                }
            )
    rows = []
    for dataset in DATASETS:
        candidates = [r for r in bilstm["variants"] if r["identity"]["dataset_id"] == dataset]
        best = max(candidates, key=lambda r: r["test"]["f1_macro"]["mean"])
        metric = best["test"]["f1_macro"]
        assert len(metric["seeds"]) == 3
        assert metric["mean"] == statistics.mean(metric["seeds"])
        assert metric["sample_sd"] == statistics.stdev(metric["seeds"])
        assert all(r["n"] == best["test_n"] for r in baselines[dataset])
        assert all(r["f1_macro"] < metric["mean"] for r in baselines[dataset])
        runs = sorted(transformer["datasets"][dataset]["runs"], key=lambda r: r["seed"])
        assert [r["seed"] for r in runs] == [42, 43, 44]
        for run in runs:
            original = load(run["history_directory"] + "/result.json")
            assert original["metrics"] == run["metrics"]
            assert original["metrics"]["test"]["n"] == best["test_n"]
        scores = [r["metrics"]["test"]["f1_macro"] for r in runs]
        tmean, tsd = statistics.mean(scores), statistics.stdev(scores)
        identity = best["identity"]
        embedding = {"fasttext": "fastText", "glove": "GloVe", "scratch": "scratch"}[
            identity["embedding"]
        ]
        variant = "BiLSTM" + (" B" if identity["architecture"] == "b" else "")
        rows.append(
            {
                "dataset": dataset,
                "test_n": best["test_n"],
                "bilstm_variant": best["variant"],
                "bilstm_label": f"{variant} / {embedding}",
                "bilstm_mean_pct": 100 * metric["mean"],
                "bilstm_sd_pp": 100 * metric["sample_sd"],
                "bilstm_run_ids": best["run_ids"],
                "transformer": "DistilBERT" if dataset in ["sst2", "snli"] else "HerBERT",
                "transformer_mean_pct": 100 * tmean,
                "transformer_sd_pp": 100 * tsd,
                "transformer_run_ids": [r["run_id"] for r in runs],
                "delta_macro_f1_pp": 100 * (tmean - metric["mean"]),
                "other_non_transformer_test_results_checked": baselines[dataset],
            }
        )
    plt.rcParams.update({"font.size": 11, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(11.4, 3.2))
    y = np.arange(4)
    for sign, field, sd, label, color in [
        (-1, "bilstm_mean_pct", "bilstm_sd_pp", "Najwyższa średnia bez Transformera", "#747b80"),
        (1, "transformer_mean_pct", "transformer_sd_pp", "Transformer", "#00804a"),
    ]:
        positions = y + sign * 0.17
        ax.barh(
            positions,
            [r[field] for r in rows],
            height=0.27,
            color=color,
            xerr=[r[sd] for r in rows],
            capsize=3,
            error_kw={"elinewidth": 1, "capthick": 1},
            label=label,
        )
        for position, row in zip(positions, rows, strict=True):
            ax.text(
                row[field] + row[sd] + 1, position, _percent(row[field]), va="center", fontsize=10
            )
    ax.set_yticks(y, [NAMES[r["dataset"]] + "\n" + r["bilstm_label"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Macro-F1 na teście (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.15)
    ax.text(104, -0.65, "Przewaga", fontsize=10, fontweight="bold", clip_on=False)
    for position, row in zip(y, rows, strict=True):
        ax.text(
            104,
            position,
            "+" + _percent(row["delta_macro_f1_pp"]) + " p.p.",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#00633b",
            clip_on=False,
        )
    ax.legend(loc="upper center", bbox_to_anchor=(0.52, 1.19), ncol=2, frameon=False, fontsize=10)
    fig.subplots_adjust(left=0.225, right=0.855, bottom=0.17, top=0.84)
    for ext in ["pdf", "png"]:
        options = {"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}
        fig.savefig(
            DEST / f"figures/slides/transformer_vs_best_nontransformer.{ext}", dpi=180, **options
        )
    plt.close(fig)
    output = {
        "scope": "descriptive comparison of reported test macro-F1; no deployment selection",
        "criterion": (
            "highest mean test macro-F1 among 15 BiLSTM variants; "
            "checked against saved baseline scores"
        ),
        "hyperparameter_selection": "validation within each predeclared variant, unchanged",
        "replications": [42, 43, 44],
        "uncertainty": "sample SD between three training runs, not CI",
        "posthoc_best_non_transformer_summary": True,
        "new_model_calls": False,
        "rows": rows,
        "sources": sources,
        "generator": {
            "path": str(Path(__file__).relative_to(ROOT)),
            **_fingerprint(Path(__file__)),
        },
    }
    (DEST / "generated/transformer_vs_best_nontransformer.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            [{k: r[k] for k in ["dataset", "bilstm_label", "delta_macro_f1_pp"]} for r in rows],
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
