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
import torch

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


def resolve_device(name: str) -> torch.device:
    """Resolve an explicit device without falling back from CUDA to CPU.

    Args:
        name: cpu or cuda, as selected by the diagnostic CLI.

    Returns:
        Requested torch device.

    Raises:
        RuntimeError: If CUDA was requested but no CUDA device is available.
        ValueError: If the device name is unsupported.
    """
    if name not in {"cpu", "cuda"}:
        raise ValueError(f"Unsupported verification device: {name}")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; enable a GPU runtime")
    return torch.device(name)


def _verify_model(
    spec: dict[str, Any],
    example: TextInput,
    steps: list[int],
    *,
    device: torch.device,
    compare_cpu: bool,
) -> dict[str, Any]:
    wrapper = BiLSTMPredictProba.load(ROOT / spec["path"], device=device)
    probabilities = wrapper.predict_proba([example])[0]
    encoded = wrapper.encode_for_attribution([example])
    embedded, _ = wrapper.attribution_embeddings(encoded)
    with torch.no_grad():
        adapter_probabilities = wrapper.attribution_logits(embedded, encoded).softmax(-1)[0]
    np.testing.assert_allclose(
        probabilities, adapter_probabilities.cpu().numpy(), atol=1e-5, rtol=1e-4
    )
    target = int(probabilities.argmax())
    cpu_wrapper = (
        BiLSTMPredictProba.load(ROOT / spec["path"], device=torch.device("cpu"))
        if compare_cpu
        else None
    )
    cpu_probability_difference = None
    if cpu_wrapper is not None:
        cpu_probabilities = cpu_wrapper.predict_proba([example])[0]
        np.testing.assert_allclose(probabilities, cpu_probabilities, atol=1e-5, rtol=1e-4)
        cpu_probability_difference = float(np.max(np.abs(probabilities - cpu_probabilities)))
    records = []
    for count in steps:
        own = explain_ig(
            wrapper,
            [example],
            backend="own",
            n_steps=count,
            model_name=spec["id"],
            task=spec["task"],
            target=target,
        )[0]
        captum = explain_ig(
            wrapper,
            [example],
            backend="captum",
            n_steps=count,
            model_name=spec["id"],
            task=spec["task"],
            target=target,
        )[0]
        np.testing.assert_allclose(own.importances(), captum.importances(), atol=1e-5, rtol=1e-4)
        record = {
            "n_steps": count,
            "max_backend_difference": max(
                (abs(a - b) for a, b in zip(own.importances(), captum.importances(), strict=True)),
                default=0.0,
            ),
            "own": asdict(own),
            "captum": asdict(captum),
        }
        if cpu_wrapper is not None:
            reference = explain_ig(
                cpu_wrapper,
                [example],
                backend="own",
                n_steps=count,
                target=target,
                model_name=spec["id"],
                task=spec["task"],
            )[0]
            np.testing.assert_allclose(
                own.importances(), reference.importances(), atol=1e-5, rtol=1e-4
            )
            record["cpu_reference"] = asdict(reference)
            record["max_cpu_gpu_difference"] = max(
                (
                    abs(a - b)
                    for a, b in zip(own.importances(), reference.importances(), strict=True)
                ),
                default=0.0,
            )
        records.append(record)
    logger.info("%s: verified %s integration steps", spec["id"], steps)
    return {
        "model_id": spec["id"],
        "training_run_id": wrapper.run_id,
        "example": example,
        "target_index": target,
        "prediction_max_cpu_gpu_difference": cpu_probability_difference,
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
    fig.suptitle(f"IG own vs Captum: 1 przykład diagnostyczny na model, {report['device']}")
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
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--compare-cpu", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=Path(config["paths"]["results"]))
    args = parser.parse_args(argv)
    if any(step < 1 for step in args.steps):
        parser.error("All integration steps must be positive")
    if args.compare_cpu and args.device != "cuda":
        parser.error("--compare-cpu requires --device cuda")
    device = resolve_device(args.device)
    specs = [s for s in config["app"]["models"] if s["family"] == "bilstm"]
    if len(specs) != len(DATASETS) or {s["task"] for s in specs} != set(DATASETS):
        raise ValueError("Verification requires exactly one canonical BiLSTM per dataset")
    inputs = [ROOT / s["path"] for s in specs] + [ROOT / "configs/config.yaml"]
    results = args.results_dir.resolve()
    config["paths"]["results"] = str(results)
    kind = "ig_verification_cuda" if device.type == "cuda" else "ig_verification"
    with ExperimentRun(ROOT, results, kind, config, inputs) as run:
        report: dict[str, Any] = {
            "run_id": run.run_id,
            "scope": "diagnostic_smoke_not_quality_evaluation",
            "device": device.type,
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "compare_cpu": args.compare_cpu,
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "score": "logit",
            "baseline": "pad",
            "integration_method": "riemann_middle",
            "models": {},
        }
        for spec in specs:
            raw = config["app"]["examples"][spec["task"]][0]
            example = raw if isinstance(raw, str) else (raw["premise"], raw["hypothesis"])
            report["models"][spec["task"]] = _verify_model(
                spec, example, args.steps, device=device, compare_cpu=args.compare_cpu
            )
        output = run.directory / f"{kind}.json"
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        figure_name = "ig_completeness_cuda.png" if device.type == "cuda" else "ig_completeness.png"
        figure = run.directory / figure_name
        _plot(report, figure)
        run.publish({output: results / output.name, figure: results / "figures" / figure.name})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
