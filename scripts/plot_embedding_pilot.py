"""Export coverage and CPU cost figures from verified preparation/pilot reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common.runs import _write_json, fingerprint_files


def main() -> None:
    """Render scientific figures with explicit scope and bind them to source bytes."""
    paths = [
        ROOT / "results" / f"{name}_preparation.json"
        for name in ("glove_en_300", "fasttext_en_300", "fasttext_pl_300")
    ]
    paths += [ROOT / "results/bilstm_embedding_cost_pilot.json"]
    before = fingerprint_files(paths, ROOT)
    directory = ROOT / "results/figures/embedding-pilot"
    directory.mkdir(parents=True, exist_ok=True)
    labels, types, train, val = [], [], [], []
    for path in paths[:3]:
        report = json.loads(path.read_text())
        for dataset, coverage in report["coverage"].items():
            labels.append(f"{dataset} / {report['upstream']['kind']}")
            types.append(coverage["vocabulary"]["type_coverage"] * 100)
            train.append(coverage["occurrences"]["train"]["fraction"] * 100)
            val.append(coverage["occurrences"]["val"]["fraction"] * 100)
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    positions = np.arange(len(labels))
    for offset, values, title in [
        (-0.24, types, "Typy słownika train"),
        (0, train, "Tokeny train"),
        (0.24, val, "Tokeny val"),
    ]:
        bars = ax.barh(positions + offset, values, height=0.22, label=title)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_yticks(positions, labels)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Pokrycie wektorami pretrained [%]")
    ax.set_title("Rzeczywiste GloVe/fastText: dokładny lookup, bez subwordów")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=3, fontsize=8)
    ax.text(
        0.01,
        -0.18,
        "Tokeny przed truncation; val-only słowa spoza słownika modelu pozostają UNK.",
        transform=ax.transAxes,
        fontsize=8,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"embedding_coverage.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    pilot = json.loads(paths[-1].read_text())
    runs = pilot["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), layout="constrained", sharey=True)
    labels = [f"{r['dataset']} / {r['architecture']} / {r['embedding']}" for r in runs]
    positions = np.arange(len(runs))
    axes[0].barh(positions, [r["training_seconds"] for r in runs])
    axes[1].barh(positions, [r["process_peak_rss_bytes"] / 2**20 for r in runs], color="#da8542")
    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Trening próbki: 8 batchy CPU [s]")
    axes[1].set_xlabel("Szczytowe RSS całego procesu [MiB]")
    for ax in axes:
        ax.set_xlim(left=0)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle(
        "Pilot CPU: rzeczywiste dane, 4 wątki, batch 32, h=128, 300d\n"
        "Próbka zbalansowana do 256 train / 64 val; RSS obejmuje pełne dane i słownik",
        fontsize=11,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"embedding_cpu_cost.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    if fingerprint_files(paths, ROOT) != before:
        raise ValueError("Figure inputs changed")
    outputs = sorted(directory.glob("*.png")) + sorted(directory.glob("*.pdf"))
    _write_json(
        ROOT / "results/embedding_pilot_figures_verification.json",
        {
            "inputs": before,
            "outputs": fingerprint_files(outputs, ROOT),
            "script": fingerprint_files([Path(__file__)], ROOT),
            "scope": "CPU sample pilot only; no GPU estimate; coverage before truncation",
        },
    )
    print(directory)


if __name__ == "__main__":
    main()
