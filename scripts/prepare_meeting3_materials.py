"""Export meeting-3 tables and figures from saved results, without model calls."""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.bilstm_figure_data import verified_comparison
from scripts.compare_bilstm_training import paired_architectures, summarize

DEST = ROOT / "report/prezentacje/spotkanie3"
GENERATED = DEST / "generated"
SOURCES = {}
NAMES = {"sst2": "SST-2", "snli": "SNLI", "polemo2": "PolEmo2-IN", "cdsc_e": "CDSC-E"}
LABELS = {
    "ig": "IG",
    "grad_x_input": "Gradient × wejście",
    "occlusion": "Okluzja",
    "occlusion_delete": "Okluzja/usuwanie",
    "occlusion_mask": "Okluzja/maskowanie",
    "random": "Losowe",
    "lime": "LIME",
    "shap": "SHAP",
    "attention_rollout": "Attention rollout",
}
COLORS = {
    "IG": "#00804a",
    "Gradient × wejście": "#787878",
    "Okluzja": "#c0392b",
    "Okluzja/usuwanie": "#c0392b",
    "Okluzja/maskowanie": "#9b59b6",
    "Losowe": "#b08800",
    "LIME": "#0072b2",
    "SHAP": "#d55e00",
    "Attention rollout": "#7c3a91",
}


def fingerprint(path):
    """Fingerprint a saved input without invoking a model."""
    path = Path(path)
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size": path.stat().st_size}


def load(relative):
    """Read JSON and register its exact source fingerprint."""
    path = ROOT / relative
    SOURCES[str(path.relative_to(ROOT))] = fingerprint(path)
    return json.loads(path.read_text())


def write(name, text):
    """Write an editable generated TeX fragment."""
    (GENERATED / name).write_text(text + "\n")


def pm(metric, scale=100):
    """Format a mean and training-seed sample SD in percent."""
    return f"${scale * metric['mean']:.2f} \\pm {scale * metric['sample_sd']:.2f}$"


def table(headers, rows, spec):
    """Build a native booktabs table shared by slides and report."""
    return "\n".join(
        [
            r"\begin{tabular}{@{}" + spec + "@{}}",
            r"\toprule",
            " & ".join(headers) + r" \\",
            r"\midrule",
            *[" & ".join(row) + r" \\" for row in rows],
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )


def plots(curves, name, intervals=False):
    """Render saved curves with common scales within each figure."""
    plt.rcParams.update(
        {"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "pdf.fonttype": 42}
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 3.45), sharex=True, sharey=True)
    for ax, metric, title in zip(
        axes,
        ("comprehensiveness", "sufficiency"),
        (
            "Spadek po zabraniu ważnych słów\n(comprehensiveness; więcej = lepiej)",
            "Spadek po zostawieniu ważnych słów\n(sufficiency; mniej = lepiej)",
        ),
    ):
        for label, points in curves:
            cells = sorted(
                [p for p in points if p.get("metric", metric) == metric],
                key=lambda p: p["k_percent"],
            )
            x = [p["k_percent"] for p in cells]
            y = [100 * (p["estimate"] if "estimate" in p else p["means"][metric]) for p in cells]
            ax.plot(x, y, label=label, color=COLORS[label], marker="o", markersize=3, linewidth=1.7)
            if intervals:
                ax.fill_between(
                    x,
                    [100 * p["lower"] for p in cells],
                    [100 * p["upper"] for p in cells],
                    color=COLORS[label],
                    alpha=0.07,
                )
        ax.axhline(0, color="#999999", lw=0.6)
        ax.grid(alpha=0.16)
        ax.set_title(title)
        ax.set_xticks([1, 5, 10, 20, 50], ["1", "5", "10", "20", "50"])
        ax.set_xlabel("Najważniejsze słowa (%)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Różnica prawdopodobieństwa (p.p.)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.015),
    )
    fig.subplots_adjust(left=0.075, right=0.99, top=0.83, bottom=0.29, wspace=0.15)
    for ext in ("pdf", "png"):
        fig.savefig(DEST / f"figures/slides/{name}.{ext}", dpi=180)
    plt.close(fig)


def main():
    """Verify saved results and export the meeting materials."""
    receipt = load("results/bilstm_training_import_verification.json")
    assert receipt["complete"] and receipt["final_jobs"] == 45
    raw = []
    for path in (Path(receipt["restored_root"]) / "results/experiments").glob(
        "*/runs/*/result.json"
    ):
        record = json.loads(path.read_text())
        if record.get("stage") == "final":
            raw.append(record)
            SOURCES[str(path.relative_to(ROOT))] = fingerprint(path)
    rows, groups = summarize(raw)
    stored = load("results/bilstm_training_comparison.json")
    assert rows == stored["variants"]
    assert paired_architectures(rows) == stored["paired_architectures"]
    for language, datasets in [("en", ["sst2", "snli"]), ("pl", ["polemo2", "cdsc_e"])]:
        out = []
        for dataset in datasets:
            for r in rows:
                ident = r["identity"]
                if ident["dataset_id"] != dataset:
                    continue
                params = {x["parameter_count"] for x in groups[r["variant"]]}
                assert len(params) == 1
                arch = ident["architecture"].upper() if ident["architecture"] != "text" else "tekst"
                emb = {"glove": "GloVe", "fasttext": "fastText", "scratch": "scratch"}[
                    ident["embedding"]
                ]
                out.append(
                    [
                        NAMES[dataset],
                        arch + "/" + emb,
                        pm(r["test"]["accuracy"]),
                        pm(r["test"]["f1_macro"]),
                        f"{params.pop() / 1e6:.2f}",
                    ]
                )
        write(
            f"bilstm_{language}.tex",
            table(["Zbiór", "Wariant", "Acc. (\\%)", "Macro-F1 (\\%)", "Param. (M)"], out, "llrrr"),
        )
    write(
        "paired.tex",
        table(
            ["Zbiór", "Embedding", "$\\Delta$ macro-F1 (p.p.)"],
            [
                [
                    NAMES[p["b"].split("--")[0]],
                    {"fasttext": "fastText", "glove": "GloVe", "scratch": "scratch"}[
                        p["b"].split("--")[-1]
                    ],
                    pm(p["b_minus_a"]["f1_macro"]),
                ]
                for p in stored["paired_architectures"]
            ],
            "llr",
        ),
    )
    transformer = load("results/transformer_training_archives_verification.json")
    imported = load("results/transformer_training_local_import.json")
    assert (
        imported["verification_report_sha256"]
        == SOURCES["results/transformer_training_archives_verification.json"]["sha256"]
    )
    assert imported["all_weights_extracted"]
    out = []
    for dataset in ["sst2", "snli", "polemo2", "cdsc_e"]:
        d = transformer["datasets"][dataset]
        runs = sorted(d["runs"], key=lambda r: r["seed"])
        assert [r["seed"] for r in runs] == [42, 43, 44]
        for run in runs:
            # Bind the archived metric to its imported original history.
            path = ROOT / run["history_directory"] / "result.json"
            local = load(str(path.relative_to(ROOT)))
            assert local["metrics"] == run["metrics"]
        values = {}
        for metric in ["accuracy", "f1_macro"]:
            v = [r["metrics"]["test"][metric] for r in runs]
            values[metric] = {"mean": statistics.mean(v), "sample_sd": statistics.stdev(v)}
        out.append(
            [
                NAMES[dataset],
                "DistilBERT" if dataset in ["sst2", "snli"] else "HerBERT",
                pm(values["accuracy"]),
                pm(values["f1_macro"]),
                str(runs[0]["metrics"]["test"]["n"]),
            ]
        )
    write(
        "transformers.tex",
        table(["Zbiór", "Model", "Acc. (\\%)", "Macro-F1 (\\%)", "$n$"], out, "llrrr"),
    )
    proof = load("results/sst2_xai_figures_verification.json")
    stats = load(proof["statistics_path"])
    assert SOURCES[proof["statistics_path"]]["sha256"] == proof["statistics_sha256"]
    assert stats["common_n"] == 250 and len(stats["jobs"]) == 39
    chosen = [
        j for j in stats["jobs"] if j["training_seed"] == 42 and j["method_seed"] in [None, 101]
    ]
    assert len(chosen) == 7
    for removal in ["delete", "mask"]:
        curves = [
            (LABELS[j["method"]], [s for s in j["statistics"] if s["removal"] == removal])
            for j in chosen
        ]
        plots(curves, "sst2_" + removal, True)
    bproof = load("results/bilstm_method_figures_verification.json")
    plot_path = bproof["figure_directory"] + "/plot_data.json"
    data = load(plot_path)
    assert SOURCES[plot_path] == bproof["plot_data_fingerprint"]
    data = data["data"]
    write(
        "coverage.tex",
        table(
            ["Wariant B", "Seed 42", "Seed 43", "Seed 44"],
            [
                [
                    NAMES[v.split("--")[0]]
                    + "/"
                    + {"fasttext": "fastText", "glove": "GloVe", "scratch": "scratch"}[
                        v.split("--")[-1]
                    ],
                    *[
                        str(
                            next(
                                g
                                for g in data["groups"]
                                if g["variant"] == v and g["training_seed"] == s
                            )["n_common"]
                        )
                        + "/6"
                        for s in [42, 43, 44]
                    ],
                ]
                for v in sorted({g["variant"] for g in data["groups"]})
            ],
            "lrrr",
        ),
    )
    contrast_rows = []
    for dataset in ["snli", "cdsc_e"]:
        g = next(
            g
            for g in data["groups"]
            if g["dataset"] == dataset
            and g["variant"].endswith("fasttext")
            and g["training_seed"] == 42
        )
        assert g["n_common"] == 6
        curves = [
            (
                LABELS.get(c["condition"]["id"], LABELS[c["condition"]["method"]]),
                c["points"],
            )
            for c in g["curves"]
            if c["removal"] == "delete" and c["condition"]["seed"] in [None, 101]
        ]
        assert len(curves) == 7
        plots(curves, dataset + "_b_delete")
        for removal in ["delete", "mask"]:
            c = next(
                c
                for c in g["contrasts_at_20"]
                if c["removal"] == removal and c["condition"]["id"] == "occlusion_delete"
            )
            contrast_rows.append(
                [
                    NAMES[dataset],
                    removal,
                    f"{100 * c['means']['comprehensiveness']:+.2f}",
                    f"{100 * c['means']['sufficiency']:+.2f}",
                ]
            )
    write(
        "sensitivity.tex",
        table(
            ["Zbiór", "Perturbacja", "$\\Delta$ comp. (p.p.)", "$\\Delta$ suff. (p.p.)"],
            contrast_rows,
            "llrr",
        ),
    )
    _, records, _, bindings = verified_comparison()
    examples = {}
    for dataset, position in [("snli", 5363), ("cdsc_e", 78)]:
        selected = [
            r
            for r in records
            if r["context"]["dataset"] == dataset
            and r["context"]["variant"].endswith("fasttext")
            and r["context"]["seed"] == 42
            and r["context"]["source_position"] == position
            and r["condition"]["id"] in ["ig", "occlusion_delete", "lime_101", "shap_101"]
        ]
        assert len(selected) == 4 and len({r["context"]["target"] for r in selected}) == 1
        examples[dataset] = {
            "selection_rule": "shortest rank-0 validation example, no outcome selection",
            "context": selected[0]["context"],
            "jobs": [r["job"] for r in selected],
        }
        lines = [
            r"\small",
            r"Cel: przewidziana klasa \textbf{"
            + ["entailment", "neutral", "contradiction"][selected[0]["context"]["target"]]
            + r"}.\par\medskip",
            r"\setlength{\fboxsep}{1.4pt}",
            r"\begin{tabular}{@{}ll@{}}",
        ]
        for cid in ["ig", "occlusion_delete", "lime_101", "shap_101"]:
            r = next(r for r in selected if r["condition"]["id"] == cid)
            attributions = r["evaluation"]["explanation"]["attributions"]
            m = max(abs(a["importance"]) for a in attributions) or 1
            for segment, label in [("premise", "P"), ("hypothesis", "H")]:
                words = []
                for a in attributions:
                    if a["segment"] != segment or a.get("kind") != "token":
                        continue
                    word = a["word"].replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
                    hue = "red" if a["importance"] >= 0 else "cyan"
                    words.append(
                        r"\colorbox{"
                        + hue
                        + f"!{40 * abs(a['importance']) / m:.1f}"
                        + "}{"
                        + word
                        + "}"
                    )
                method = {
                    "ig": "IG",
                    "occlusion_delete": "Okluzja",
                    "lime_101": "LIME",
                    "shap_101": "SHAP",
                }[cid]
                lines.append(
                    (method if label == "P" else "")
                    + " "
                    + label
                    + " & "
                    + " ".join(words)
                    + r" \\[2pt]"
                )
        lines.append(r"\end{tabular}")
        write(dataset + "_example.tex", "\n".join(lines))
    diagnostic = load("results/bilstm_ig_diagnostics_completion.json")
    assert diagnostic["coverage"]["counts"] == {
        "accepted": 81,
        "numerical_failure": 5,
        "timeout": 4,
        "execution_error": 0,
        "pending": 0,
    }
    gauss = load("results/bilstm_ig_gauss_B_validation_analysis.json")
    max_difference = max(c["captum_max_raw_difference"] for c in gauss["cases"])
    assert round(max_difference / 1e-9, 2) == 3.98
    load("results/bilstm_method_comparison_completion.json")
    manifest = {
        "scope": "meeting3 exports from saved results only",
        "new_model_calls": False,
        "sources": SOURCES,
        "bilstm_variants": 15,
        "bilstm_final_runs": 45,
        "transformer_final_runs": 12,
        "sst2_xai_jobs": 39,
        "b_diagnostic_accepted": 81,
        "b_diagnostic_planned": 90,
        "captum_max_raw_difference_256": max_difference,
        "examples": examples,
        "comparison_bindings": bindings,
        "pending_transformer_xai": ["polemo2", "snli", "cdsc_e"],
    }
    (GENERATED / "source_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "bilstm_final_runs": len(raw),
                "sst2_selected_curves": len(chosen),
                "examples": list(examples),
                "new_model_calls": False,
            }
        )
    )


if __name__ == "__main__":
    main()
