"""Scientific B figures with matched inputs, separate seeds and empirical paired dots."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

METRICS = ("comprehensiveness", "sufficiency")
SHORT = {"comprehensiveness": "Comp (higher is better)", "sufficiency": "Suff (lower is better)"}
PDF_METADATA = {"Creator": "xai-nlp-snli", "CreationDate": None, "ModDate": None}
COLORS = {
    "ig": "#111827",
    "random": "#7b8798",
    "occlusion_delete": "#d97706",
    "occlusion_mask": "#9a3412",
    "grad_x_input": "#7c3aed",
    "lime": "#059669",
    "shap": "#2563eb",
}


def label(condition):
    """Readable method and replication labels without hiding explanation seeds."""
    name = {
        "ig": "IG",
        "random": "Random",
        "grad_x_input": "Gradient x input",
        "occlusion": "Occlusion",
        "lime": "LIME",
        "shap": "SHAP",
    }[condition["method"]]
    if condition["method"] == "occlusion":
        return f"{name}/{condition['mode']}"
    return f"{name}/{condition['seed']}" if condition["seed"] is not None else name


def appearance(condition):
    """Use family color and explicit explanation-seed line style."""
    key = condition["id"] if condition["method"] == "occlusion" else condition["method"]
    return {
        "color": COLORS[key],
        "linestyle": {None: "-", 101: "-", 102: "--", 103: ":"}[condition["seed"]],
        "linewidth": 2.3 if condition["method"] == "ig" else 1.3,
        "marker": "o",
        "markersize": 3.2,
        "label": label(condition),
    }


def variant_title(variant):
    """Dataset language, recurrent architecture and embedding identity."""
    dataset, _, architecture, embedding = variant.split("--")
    embedding = {"fasttext": "fastText", "glove": "GloVe"}.get(embedding, embedding)
    dataset_name = "SNLI (EN)" if dataset == "snli" else "CDSC-E (PL)"
    return f"{dataset_name} | {architecture.upper()} / {embedding}"


def style(ax):
    """Keep zero and negative values visible on clearly labeled axes."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.18)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#64748b", linewidth=0.7)
    ax.tick_params(labelsize=9)


def curve_limits(data):
    """Share metric scales across all curve figures, without clipping negative means."""
    limits = {}
    for metric in METRICS:
        values = [
            0.0,
            *[
                100 * p["means"][metric]
                for g in data["groups"]
                for c in g["curves"]
                for p in c["points"]
            ],
        ]
        low, high = min(values), max(values)
        margin = max(2.0, (high - low) * 0.08)
        limits[metric] = (low - margin, high + margin)
    return limits


def draw_curves(ax, group, removal, metric, limits, allowed=None):
    """Draw conditional means for one model and exactly its IG-accepted cohort."""
    for curve in group["curves"]:
        if curve["removal"] != removal or (
            allowed is not None and curve["condition"]["id"] not in allowed
        ):
            continue
        ax.plot(
            [p["k_percent"] for p in curve["points"]],
            [100 * p["means"][metric] for p in curve["points"]],
            **appearance(curve["condition"]),
        )
    style(ax)
    ax.set_xticks(data_k := [1, 5, 10, 20, 50])
    ax.set_xlim(min(data_k) - 1, max(data_k) + 1)
    ax.set_ylim(*limits[metric])
    ax.set_xlabel("Top-k visible words (%)", fontsize=10)
    ax.set_ylabel(f"{SHORT[metric]}\nProbability drop (percentage points)", fontsize=9)


def overview(data, removal, limits):
    """Meeting view: both languages, fastText, train42 and stochastic method101."""
    allowed = {
        "ig",
        "random_101",
        "occlusion_delete",
        "occlusion_mask",
        "grad_x_input",
        "lime_101",
        "shap_101",
    }
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.1))
    for row, dataset in enumerate(("snli", "cdsc_e")):
        group = next(
            g
            for g in data["groups"]
            if g["variant"] == f"{dataset}--bilstm--b--fasttext" and g["training_seed"] == 42
        )
        for col, metric in enumerate(METRICS):
            draw_curves(axes[row, col], group, removal, metric, limits, allowed)
            title = "SNLI (EN)" if dataset == "snli" else "CDSC-E (PL)"
            axes[row, col].set_title(
                f"{title} | common n={group['n_common']}/{group['n_planned']}", fontsize=12
            )
    fig.suptitle(f"BiLSTM B / fastText: matched comp/suff | {removal}", fontsize=17, y=0.98)
    fig.text(
        0.5,
        0.925,
        "Training seed 42 | stochastic method seed 101 | "
        "identical inputs and targets within each task",
        ha="center",
        fontsize=11,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.105),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.5,
        0.018,
        "Purposive validation inputs; no population CI. Lines connect measured k. "
        "All seeds are retained in the appendix.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.085, right=0.98, top=0.86, bottom=0.19, hspace=0.4, wspace=0.26)
    return fig


def all_seed_curves(data, variant, removal, limits):
    """Full-method curve appendix with separate training and explanation seeds."""
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 9.7), sharex=True, sharey="row")
    for col, seed in enumerate((42, 43, 44)):
        group = next(
            g for g in data["groups"] if g["variant"] == variant and g["training_seed"] == seed
        )
        for row, metric in enumerate(METRICS):
            draw_curves(axes[row, col], group, removal, metric, limits)
            axes[row, col].set_title(
                f"Train seed {seed} | common n={group['n_common']}/{group['n_planned']}",
                fontsize=11,
            )
            if col:
                axes[row, col].set_ylabel("")
    fig.suptitle(f"{variant_title(variant)} | {removal} | all method seeds", fontsize=16, y=0.98)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.175),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.text(
        0.5,
        0.018,
        "Same IG-accepted IDs for every curve within a panel. "
        "No averaging of seeds; no population CI.",
        ha="center",
        fontsize=10,
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.27, hspace=0.37, wspace=0.22)
    return fig


def paired_dots(data, variant, removal):
    """Show each paired input difference and its mean at the illustrative k=20%."""
    refs = [c for c in data["conditions"] if c["id"] != "ig"]
    fig, axes = plt.subplots(2, 3, figsize=(15.8, 11.2), sharex=True, sharey=True)
    for col, seed in enumerate((42, 43, 44)):
        group = next(
            g for g in data["groups"] if g["variant"] == variant and g["training_seed"] == seed
        )
        by_id = {
            d["condition"]["id"]: d for d in group["contrasts_at_20"] if d["removal"] == removal
        }
        for row, metric in enumerate(METRICS):
            ax = axes[row, col]
            for y, condition in enumerate(refs):
                dot = by_id[condition["id"]]
                values = np.asarray(dot["differences"][metric]) * 100
                offsets = np.linspace(-0.18, 0.18, len(values))
                ax.scatter(
                    values,
                    y + offsets,
                    s=22,
                    color=appearance(condition)["color"],
                    alpha=0.7,
                    zorder=3,
                )
                ax.scatter(
                    dot["means"][metric] * 100, y, marker="D", s=32, color="#111827", zorder=4
                )
            ax.set_xlim(-105, 105)
            ax.set_ylim(len(refs) - 0.6, -0.6)
            ax.set_xticks([-100, -50, 0, 50, 100])
            ax.set_yticks(range(len(refs)), [label(c) for c in refs], fontsize=8)
            ax.tick_params(labelleft=(col == 0), labelsize=8)
            ax.axvline(0, color="#334155", linewidth=0.9)
            ax.grid(axis="x", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            direction = "Positive favors IG" if row == 0 else "Negative favors IG"
            ax.set_title(
                f"{'Comp' if row == 0 else 'Suff'} | train {seed} | "
                f"n={group['n_common']}\n{direction}",
                fontsize=10,
            )
            ax.set_xlabel("IG - reference (percentage points)", fontsize=9)
    fig.suptitle(
        f"{variant_title(variant)} | {removal} | paired differences at k=20%", fontsize=15, y=0.98
    )
    legend = [
        Line2D([], [], marker="o", linestyle="none", color="#64748b", label="One common input"),
        Line2D([], [], marker="D", linestyle="none", color="#111827", label="Mean of these inputs"),
    ]
    fig.legend(
        handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=2, frameon=False
    )
    fig.text(
        0.5,
        0.012,
        "Vertical offsets separate input dots only. "
        "Empirical spread is not a confidence interval; no pooling of seeds.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.14, right=0.98, top=0.90, bottom=0.13, hspace=0.34, wspace=0.18)
    return fig


def coverage(data):
    """Make the nine missing IG results visible before displaying conditional metrics."""
    variants = sorted({g["variant"] for g in data["groups"]})
    values = [
        [
            next(
                g["n_common"]
                for g in data["groups"]
                if g["variant"] == v and g["training_seed"] == s
            )
            for s in (42, 43, 44)
        ]
        for v in variants
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.1))
    image = ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=6, aspect="auto")
    ax.set_xticks(range(3), [42, 43, 44])
    ax.set_yticks(range(len(variants)), [variant_title(v) for v in variants], fontsize=10)
    ax.set_xlabel("Training seed")
    for i, row in enumerate(values):
        for j, n in enumerate(row):
            ax.text(
                j,
                i,
                f"{n}/6",
                ha="center",
                va="center",
                color="white" if n >= 5 else "#111827",
                fontsize=13,
                fontweight="bold",
            )
    fig.colorbar(image, ax=ax, ticks=range(7), label="Accepted IG inputs / 6 planned")
    fig.suptitle("IG availability on the diagnostic validation cohort", fontsize=15, y=0.97)
    fig.text(
        0.5, 0.87, "IG: 81/90 | each of 12 reference conditions: 90/90", ha="center", fontsize=11
    )
    fig.text(
        0.5,
        0.02,
        "5 numerical failures + 4 timeouts remain unavailable. "
        "All paired curves use the accepted IG inputs within each model.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.32, right=0.94, top=0.79, bottom=0.15)
    return fig


def render_figures(data, directory):
    """Export 23 PNG/PDF pairs and a three-page meeting figure PDF."""
    directory.mkdir(parents=True, exist_ok=True)
    limits = curve_limits(data)
    figures = []
    bundle = directory / "bilstm_b_meeting_figures.pdf"
    with PdfPages(bundle, metadata=PDF_METADATA) as pdf:
        primary = [
            ("coverage", coverage(data)),
            ("overview-delete", overview(data, "delete", limits)),
            ("overview-mask", overview(data, "mask", limits)),
        ]
        for name, fig in primary:
            paths = save_figure(fig, directory, name)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            figures.append({"name": name, "kind": "meeting", "paths": paths})
    for variant in sorted({g["variant"] for g in data["groups"]}):
        for removal in ("delete", "mask"):
            for kind, fig in (
                ("curves", all_seed_curves(data, variant, removal, limits)),
                ("paired", paired_dots(data, variant, removal)),
            ):
                name = f"{variant}--{removal}--{kind}"
                paths = save_figure(fig, directory, name)
                plt.close(fig)
                figures.append(
                    {
                        "name": name,
                        "kind": kind,
                        "variant": variant,
                        "removal": removal,
                        "paths": paths,
                    }
                )
    return figures, bundle


def save_figure(fig, directory, name):
    """Save raster and vector exports with deterministic PDF metadata."""
    paths = []
    for suffix in ("png", "pdf"):
        path = directory / f"{name}.{suffix}"
        fig.savefig(
            path, dpi=170, bbox_inches="tight", metadata=PDF_METADATA if suffix == "pdf" else None
        )
        paths.append(path.name)
    return paths
