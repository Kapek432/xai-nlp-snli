"""Export scientific SST-2 curves and paired effects without pooling seeds."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval.xai_figure_data import METHODS, STOCHASTIC

LABELS = {
    "ig": "IG",
    "grad_x_input": "Gradient × input",
    "attention_rollout": "Rollout",
    "occlusion": "Occlusion",
    "lime": "LIME",
    "shap": "SHAP",
    "random": "Random",
}
COLORS = dict(
    zip(
        METHODS,
        ["#0072B2", "#CC79A7", "#B38A00", "#009E73", "#E69F00", "#D55E00", "#666666"],
        strict=True,
    )
)
MARKERS = dict(zip(METHODS, ["o", "s", "^", "D", "P", "X", "v"], strict=True))
METRICS = {"comprehensiveness": "Comprehensiveness", "sufficiency": "Sufficiency"}
REMOVALS = {"delete": "usuwanie", "mask": "maskowanie"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.16)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)


def _save(fig, directory, name):
    paths = []
    for suffix in ("png", "pdf"):
        path = directory / f"{name}.{suffix}"
        metadata = (
            {"Creator": "xai-nlp-snli", "CreationDate": None, "ModDate": None}
            if suffix == "pdf"
            else None
        )
        fig.savefig(path, dpi=170, bbox_inches="tight", metadata=metadata)
        paths.append(path)
    plt.close(fig)
    return paths


def _curves(report, metric, removal):
    fig, axes = plt.subplots(3, 3, figsize=(15.6, 10.4), sharex=True, sharey=True)
    lookup = {(j["training_seed"], j["method"], j["method_seed"]): j for j in report["jobs"]}
    for row, method_seed in enumerate((101, 102, 103)):
        for col, training_seed in enumerate((42, 43, 44)):
            ax = axes[row, col]
            for method in METHODS:
                job = lookup[(training_seed, method, method_seed if method in STOCHASTIC else None)]
                points = sorted(
                    (
                        s
                        for s in job["statistics"]
                        if s["metric"] == metric and s["removal"] == removal
                    ),
                    key=lambda s: s["k_percent"],
                )
                x = [p["k_percent"] for p in points]
                ax.fill_between(
                    x,
                    [100 * p["lower"] for p in points],
                    [100 * p["upper"] for p in points],
                    color=COLORS[method],
                    alpha=0.065,
                    linewidth=0,
                )
                ax.plot(
                    x,
                    [100 * p["estimate"] for p in points],
                    color=COLORS[method],
                    marker=MARKERS[method],
                    markersize=4,
                    linewidth=1.4,
                    linestyle="--" if method == "random" else "-",
                    label=LABELS[method],
                )
            ax.axhline(0, color="#888888", linewidth=0.6)
            ax.set_title(f"Trening {training_seed} | seed losowy {method_seed}", fontsize=10)
            ax.set_xticks([1, 5, 10, 20, 50])
            ax.set_xlim(0, 52)
            _style(ax)
    direction = "więcej = lepiej" if metric == "comprehensiveness" else "mniej = lepiej"
    fig.suptitle(
        f"SST-2: {METRICS[metric]} - {REMOVALS[removal]} ({direction})", fontsize=16, y=0.99
    )
    fig.supxlabel("Wybrane słowa k [%]", y=0.14, fontsize=11)
    fig.supylabel("Średni spadek prawdopodobieństwa [p.p.]", x=0.014, fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.065),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.5,
        0.025,
        "Wspólne 250 ID; punktowe warunkowe CI 95%, 1000 resampli po ID. Bez poolingu seedów.\n"
        "Metody deterministyczne powtórzono w wierszach tylko wizualnie - nie są to nowe runy.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.925, bottom=0.195, hspace=0.27, wspace=0.12)
    return fig


def _forest(report, metric, removal):
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 6.9), sharey=True, sharex=True)
    conditions = [
        (method, seed)
        for method in METHODS
        if method != "random"
        for seed in ((101, 102, 103) if method in STOCHASTIC else (None,))
    ]
    labels = [LABELS[method] + (f" ({seed})" if seed else "") for method, seed in conditions]
    for ax, training in zip(axes, (42, 43, 44), strict=True):
        for y, (method, seed) in enumerate(conditions):
            entry = next(
                c
                for c in report["comparisons"]
                if c["training_seed"] == training
                and c["method"] == method
                and c["method_seed"] == seed
            )
            point = next(
                s
                for s in entry["results"]
                if s["metric"] == metric and s["removal"] == removal and s["k_percent"] == 20
            )
            lower, upper, value = (100 * point[key] for key in ("lower", "upper", "estimate"))
            # A percentile interval need not contain the original estimate.
            ax.hlines(y, lower, upper, color=COLORS[method], linewidth=1.8)
            ax.plot(
                [lower, upper],
                [y, y],
                linestyle="none",
                marker="|",
                color=COLORS[method],
                markersize=7,
            )
            ax.scatter(value, y, color=COLORS[method], marker=MARKERS[method], s=35, zorder=3)
        ax.axvline(0, color="#444444", linewidth=1, linestyle="--")
        ax.set_title(f"Seed treningu {training}", fontsize=12)
        ax.set_yticks(range(len(conditions)), labels)
        _style(ax)
    axes[0].invert_yaxis()
    direction = "na prawo" if metric == "comprehensiveness" else "na lewo"
    fig.suptitle(
        f"SST-2: metoda minus random, k = 20%\n"
        f"{METRICS[metric]} - {REMOVALS[removal]}; korzystniej {direction}",
        fontsize=15,
        y=0.98,
    )
    fig.supxlabel("Różnica średniego spadku prawdopodobieństwa [p.p.]", y=0.13, fontsize=11)
    fig.text(
        0.5,
        0.045,
        "Te same 250 ID i checkpoint w każdej parze; punktowe warunkowe CI 95%.\n"
        "LIME/SHAP: ten sam seed randomu; metody deterministyczne: random101. "
        "Brak korekty wielokrotnych porównań.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.16, right=0.985, top=0.81, bottom=0.20, wspace=0.12)
    return fig


def _cost(imported, ids):
    jobs = [j for j in imported["jobs"] if j["experiment_id"] in ids]
    fig, (total, points) = plt.subplots(1, 2, figsize=(14, 6.6))
    descriptions = []
    for y, method in enumerate(METHODS):
        entries = [j for j in jobs if j["method"] == method]
        times = [j["published_wall_seconds"] / 60 for j in entries]
        amount = sum(times)
        total.barh(y, amount, color=COLORS[method], alpha=0.8)
        total.text(amount + 0.5, y, f"{amount:.1f}", va="center", fontsize=10)
        offsets = np.linspace(-0.14, 0.14, len(entries))
        for entry, timing, offset in zip(entries, times, offsets, strict=True):
            points.scatter(
                timing,
                y + offset,
                color=COLORS[method],
                marker={42: "o", 43: "s", 44: "^"}[entry["training_seed"]],
                s=34,
                alpha=0.8,
            )
        counts = sorted({j["evaluated_n"] for j in entries})
        descriptions.append(
            f"{LABELS[method]} ({len(entries)} runów × {'/'.join(map(str, counts))} ID)"
        )
    for ax in (total, points):
        ax.set_yticks(
            range(len(METHODS)), descriptions if ax is total else [LABELS[m] for m in METHODS]
        )
        ax.invert_yaxis()
        _style(ax)
    total.set_xlim(
        0,
        max(
            sum(j["published_wall_seconds"] / 60 for j in jobs if j["method"] == m) for m in METHODS
        )
        * 1.15,
    )
    total.set_xlabel("Suma ukończonych wywołań [min]")
    points.set_xlabel("Czas pojedynczego ukończonego wywołania [min]")
    total.set_title("Zaobserwowany łączny koszt 39 publikacji")
    points.set_title("Każdy punkt = jeden job; trening 42/43/44: ○/□/△")
    fig.suptitle("SST-2, Tesla T4: zarejestrowane czasy ukończonych wywołań", fontsize=15)
    fig.text(
        0.5,
        0.03,
        "Różne n i liczby jobów; nie jest to kontrolowany benchmark szybkości metod.\n"
        "Czas obejmuje ładowanie/weryfikację/publikację; "
        "nie obejmuje wcześniejszych nieudanych prób ani pilota.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.20, right=0.985, top=0.86, bottom=0.17, wspace=0.6)
    return fig


def render_figures(report: dict, imported: dict, directory: Path) -> list[dict]:
    """Export all declared conditions as readable raster and vector figures."""
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": True}
    )
    figures = []
    for metric in METRICS:
        for removal in REMOVALS:
            for kind, figure in [
                ("curves", _curves(report, metric, removal)),
                ("paired_k20", _forest(report, metric, removal)),
            ]:
                name = f"sst2_{kind}_{metric}_{removal}"
                paths = _save(figure, directory, name)
                figures.append(
                    {
                        "name": name,
                        "kind": kind,
                        "metric": metric,
                        "removal": removal,
                        "paths": [p.name for p in paths],
                    }
                )
    paths = _save(
        _cost(imported, {j["experiment_id"] for j in report["jobs"]}),
        directory,
        "sst2_publication_wall_times",
    )
    figures.append(
        {
            "name": "sst2_publication_wall_times",
            "kind": "observed_publication_time",
            "paths": [p.name for p in paths],
        }
    )
    return figures
