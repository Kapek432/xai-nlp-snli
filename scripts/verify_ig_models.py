"""Export numerical IG correctness controls on own EN/PL BiLSTM and Transformers."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.registry import ModelRegistry
from api.settings import load_settings
from common.archives import verified_archive, write_archive
from common.config import load_config
from common.runs import _write_json, fingerprint_files
from eval.explanation_store import digest
from eval.ig_diagnostics import analytical_control, validate_steps, verify_wrapper
from eval.xai_figure_data import fingerprint


def render(report, directory):
    """Plot raw completeness and backend word-score differences without normalization."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    files = []
    for kind in ("completeness", "backend_parity"):
        fig, axes = plt.subplots(2, 4, figsize=(16, 8.5), squeeze=False)
        for ax, block in zip(axes.flat, report["models"], strict=True):
            x = [r["n_steps"] for r in block["records"]]
            if kind == "completeness":
                for backend, marker, style in [("own", "o", "-"), ("captum", "x", "--")]:
                    ax.plot(
                        x,
                        [
                            abs(r[backend]["metadata"]["convergence_delta"])
                            for r in block["records"]
                        ],
                        marker=marker,
                        linestyle=style,
                        label=backend,
                    )
                ax.set_ylabel("|suma surowych IG - różnica logitu|")
                ax.legend()
            else:
                ax.plot(
                    x,
                    [r["max_backend_difference"] for r in block["records"]],
                    marker="o",
                    color="#0072B2",
                )
                ax.set_ylabel("max |IG own - IG Captum|, słowa")
            ax.set_title(block["model_id"], fontsize=10)
            ax.set_xscale("log", base=2)
            ax.set_xticks(x, labels=x)
            ax.set_yscale("symlog", linthresh=1e-7)
            ax.set_ylim(bottom=0)
            if kind == "backend_parity":
                ax.set_ylim(0, 2e-6)
            ax.set_xlabel("Kroki IG")
            ax.grid(alpha=0.2)
        fig.suptitle(
            "Kontrola IG EN/PL: "
            + ("błąd zupełności" if kind == "completeness" else "zgodność backendów"),
            fontsize=16,
        )
        fig.text(
            0.5,
            0.015,
            "CPU; po jednym przykładzie diagnostycznym na model. "
            "Stałe: target, PAD, logit, suma, midpoint.\n"
            "Błąd nie musi maleć monotonicznie. "
            "To kontrola numeryczna, nie ocena jakości wyjaśnień.",
            ha="center",
            fontsize=10,
        )
        fig.tight_layout(rect=(0, 0.07, 1, 0.95))
        for suffix in ("png", "pdf"):
            path = directory / f"ig_{kind}_en_pl.{suffix}"
            fig.savefig(
                path,
                dpi=170,
                bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None} if suffix == "pdf" else None,
            )
            files.append(path)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7))
    for ax, name in zip(axes, ("linear", "quartic"), strict=True):
        rows = report["analytical"][name]
        for key, label in [
            ("absolute_delta", "Błąd zupełności"),
            ("max_exact_error", "Błąd względem dokładnych IG"),
        ]:
            ax.plot([r["n_steps"] for r in rows], [r[key] for r in rows], marker="o", label=label)
        ax.set(
            title="Funkcja " + ("liniowa" if name == "linear" else "czwartego stopnia"),
            xlabel="Kroki IG",
            ylabel="Błąd bezwzględny [logit]",
        )
        ax.set_xscale("log", base=2)
        ax.set_yscale("symlog", linthresh=1e-12)
        ax.set_ylim(bottom=0)
        if name == "linear":
            ax.set_ylim(0, 1e-10)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Kontrola analityczna IG z dokładnie znanym rozwiązaniem")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        path = directory / f"ig_analytical_control.{suffix}"
        fig.savefig(
            path,
            dpi=170,
            bbox_inches="tight",
            metadata={"CreationDate": None, "ModDate": None} if suffix == "pdf" else None,
        )
        files.append(path)
    plt.close(fig)
    return files


def main(argv=None):
    """Run an explicit CPU numerical sweep, bind all sources and export PNG/PDF/data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    args = parser.parse_args(argv)
    validate_steps(args.steps)
    torch.set_num_threads(4)
    settings = load_settings()
    config = load_config()
    chosen = [settings.models[f"bilstm_{d}"] for d in ("sst2", "snli", "polemo2", "cdsc_e")]
    chosen += [
        settings.models[name]
        for name in ("distilbert_sst2", "distilbert_snli", "herbert_polemo2", "herbert_cdsc_e")
    ]
    paths = [
        ROOT / "configs/config.yaml",
        ROOT / "eval/ig_diagnostics.py",
        ROOT / "scripts/verify_ig_models.py",
        ROOT / "explain/ig.py",
        ROOT / "neural/attribution.py",
        ROOT / "neural/transformer.py",
        ROOT / "neural/bilstm.py",
        ROOT / "common/words.py",
    ]
    for spec in chosen:
        if spec.path is None:
            raise ValueError("Missing diagnostic checkpoint")
        paths += (
            sorted(p for p in spec.path.rglob("*") if p.is_file())
            if spec.path.is_dir()
            else [spec.path]
        )
    inputs = fingerprint_files(paths, ROOT)
    context = {
        "inputs": inputs,
        "steps": args.steps,
        "device": "cpu",
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "captum", "transformers", "numpy", "matplotlib")
        },
    }
    identity = "ig-diagnostics--" + digest(context)
    directory = ROOT / "results/figures" / identity
    directory.mkdir(parents=True, exist_ok=True)
    report = {
        "analysis_id": identity,
        "scope": "diagnostic_numeric_correctness_not_quality_evaluation",
        "context": context,
        "analytical": analytical_control(args.steps),
        "models": [],
    }
    for spec in chosen:
        print("Kontrola", spec.id, flush=True)
        registry = ModelRegistry({spec.id: spec})
        wrapper = registry.get(spec.id)
        raw = config["app"]["examples"][spec.task][0]
        example = raw if isinstance(raw, str) else (raw["premise"], raw["hypothesis"])
        block = verify_wrapper(wrapper, example, args.steps, model_id=spec.id, dataset_id=spec.task)
        if block["structural_embedding_max_displacement"] != 0:
            raise ValueError("Special token embeddings changed along IG path")
        report["models"].append(block)
        del wrapper, registry
        gc.collect()
    if fingerprint_files(paths, ROOT) != inputs:
        raise ValueError("Diagnostic sources changed during execution")
    json.dumps(report, allow_nan=False)
    _write_json(directory / "diagnostics.json", report)
    files = render(report, directory) + [directory / "diagnostics.json"]
    archive = ROOT / "results/large" / f"{identity}.zip"
    if not archive.exists():
        write_archive(
            directory,
            archive,
            files,
            "ig_diagnostics_manifest.json",
            {"kind": "ig_numerical_diagnostics", "analysis_id": identity},
        )
    with verified_archive(archive, "ig_diagnostics_manifest.json") as (_, manifest):
        if manifest["analysis_id"] != identity:
            raise ValueError("Archive identity mismatch")
    evidence = {
        "analysis_id": identity,
        "directory": str(directory.relative_to(ROOT)),
        "archive": str(archive.relative_to(ROOT)),
        "archive_fingerprint": fingerprint(archive),
        "files": {p.name: fingerprint(p) for p in files},
        "models_n": 8,
        "step_counts": args.steps,
        "scope": report["scope"],
        "visual_inspection": "pending",
        "no_gpu_used": True,
    }
    _write_json(ROOT / "results/ig_models_verification.json", evidence)
    print(json.dumps(evidence, ensure_ascii=False), flush=True)
    return evidence


if __name__ == "__main__":
    main()
