"""Save an IG correctness smoke run on curated examples and local BiLSTM checkpoints."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import load_config
from common.interface import TextInput
from common.runs import ExperimentRun
from common.tasks import DATASETS
from explain.ig import explain_ig
from neural.bilstm import BiLSTMPredictProba

logger = logging.getLogger(__name__)


def _verify_model(spec: dict[str, Any], example: TextInput, steps: list[int]) -> dict[str, Any]:
    wrapper = BiLSTMPredictProba.load(ROOT / spec["path"])
    records = []
    for count in steps:
        own = explain_ig(
            wrapper,
            [example],
            backend="own",
            n_steps=count,
            model_name=spec["id"],
            task=spec["task"],
        )[0]
        captum = explain_ig(
            wrapper,
            [example],
            backend="captum",
            n_steps=count,
            model_name=spec["id"],
            task=spec["task"],
        )[0]
        np.testing.assert_allclose(own.importances(), captum.importances(), atol=1e-5, rtol=1e-4)
        records.append(
            {
                "n_steps": count,
                "max_backend_difference": max(
                    (
                        abs(a - b)
                        for a, b in zip(own.importances(), captum.importances(), strict=True)
                    ),
                    default=0.0,
                ),
                "own": asdict(own),
                "captum": asdict(captum),
            }
        )
    logger.info("%s: verified %s integration steps", spec["id"], steps)
    return {
        "model_id": spec["id"],
        "training_run_id": wrapper.run_id,
        "example": example,
        "records": records,
    }


def _plot(report: dict[str, Any], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), squeeze=False)
    for ax, (dataset, block) in zip(axes.flat, report["models"].items(), strict=True):
        for backend in ["own", "captum"]:
            ax.plot(
                [r["n_steps"] for r in block["records"]],
                [abs(r[backend]["metadata"]["convergence_delta"]) for r in block["records"]],
                marker="o" if backend == "own" else "x",
                label=backend,
                linestyle="-" if backend == "own" else "--",
            )
        ax.set(
            title=f"{DATASETS[dataset].title} / BiLSTM",
            xlabel="Liczba kroków IG [kroki]",
            ylabel="Błąd zupełności |delta| [logit]",
        )
        ax.set_yscale("symlog", linthresh=1e-8)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle("IG own vs Captum: 1 przykład diagnostyczny na model, CPU")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    """Verify all four local models and publish versioned results and a diagnostic figure.

    Args:
        argv: Optional command-line arguments overriding diagnostic integration steps.
    """
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--steps", type=int, nargs="+", default=config["explain"]["ig"]["verification_steps"]
    )
    args = parser.parse_args(argv)
    if any(step < 1 for step in args.steps):
        parser.error("All integration steps must be positive")
    specs = [s for s in config["app"]["models"] if s["family"] == "bilstm"]
    inputs = [ROOT / s["path"] for s in specs] + [ROOT / "configs/config.yaml"]
    results = Path(config["paths"]["results"])
    with ExperimentRun(ROOT, results, "ig_verification", config, inputs) as run:
        report: dict[str, Any] = {
            "run_id": run.run_id,
            "scope": "diagnostic_smoke_not_quality_evaluation",
            "device": "cpu",
            "score": "logit",
            "baseline": "pad",
            "integration_method": "riemann_middle",
            "models": {},
        }
        for spec in specs:
            raw = config["app"]["examples"][spec["task"]][0]
            example = raw if isinstance(raw, str) else (raw["premise"], raw["hypothesis"])
            report["models"][spec["task"]] = _verify_model(spec, example, args.steps)
        output = run.directory / "ig_verification.json"
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        figure = run.directory / "ig_completeness.png"
        _plot(report, figure)
        run.publish({output: results / output.name, figure: results / "figures" / figure.name})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
