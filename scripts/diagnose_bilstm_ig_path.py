"""Diagnose a fixed PAD-to-input path without changing production IG defaults."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from explain.quadrature import adaptive_simpson
from neural.bilstm import BiLSTMPredictProba
from scripts.compare_bilstm_training import fingerprint


def diagnose(
    model, text, position, *, local_completeness=False, baseline_kind="pad", max_evaluations=12000
):
    """Check the same target and baseline in float64 using two quadrature budgets."""
    batch = model.encode_for_attribution([text])
    actual, baseline = model.attribution_embeddings(batch)
    with torch.no_grad():
        original = model.attribution_logits(actual, batch)[0].numpy()
    target = int(original.argmax())
    model.model.double()
    actual, baseline = model.attribution_embeddings(batch)
    if baseline_kind == "unk":
        with torch.no_grad():
            reference = model.model.embedding.weight[model.vocab.unk_id].expand_as(actual)
            baseline = torch.where(batch.special_mask.unsqueeze(-1), actual, reference)
    displacement = actual - baseline
    cache = {}

    def value(alpha):
        with torch.no_grad():
            return float(
                model.attribution_logits(baseline + alpha * displacement, batch)[0, target]
            )

    def gradient(alpha):
        if alpha not in cache:
            embedded = (baseline + alpha * displacement).detach().requires_grad_()
            score = model.attribution_logits(embedded, batch)[0, target]
            derivative = torch.autograd.grad(score, embedded)[0]
            vector = (derivative * displacement).sum(-1)[0].detach().numpy()
            cache[alpha] = (float(score.detach()), vector)
        return cache[alpha][1]

    delta = value(1.0) - value(0.0)
    scan = []
    for alpha in np.linspace(0, 1, 257):
        vector = gradient(float(alpha))
        scan.append([float(alpha), cache[float(alpha)][0], float(vector.sum())])
    peak = max(scan, key=lambda row: abs(row[2]))
    fd = []
    for alpha in (0.01, peak[0], 0.5, 0.99):
        derivative = float(gradient(alpha).sum())
        finite = (value(alpha + 1e-7) - value(alpha - 1e-7)) / 2e-7
        fd.append(
            {
                "alpha": alpha,
                "autograd": derivative,
                "finite_difference": finite,
                "relative_difference": abs(derivative - finite) / max(1.0, abs(derivative)),
            }
        )
    runs = []
    vectors = []
    for tolerance, panels in ((1e-4, 16), (1e-5, 32)):
        integrated, info = adaptive_simpson(
            gradient,
            tolerance=tolerance,
            panels=panels,
            max_evaluations=max_evaluations,
            total_primitive=(lambda alpha: cache[alpha][0]) if local_completeness else None,
        )
        vectors.append(integrated)
        runs.append(
            {
                "quadrature": info,
                "token_attributions": integrated.tolist(),
                "attribution_sum": float(integrated.sum()),
                "convergence_delta": float(integrated.sum() - delta),
            }
        )
        print(
            f"row={position} tolerance={tolerance} evals={info['evaluations']} "
            f"complete={info['converged']} delta={runs[-1]['convergence_delta']}",
            flush=True,
        )
    token_difference = float(np.max(np.abs(vectors[0] - vectors[1])))
    endpoint_difference = abs(value(1.0) - float(original[target]))
    return {
        "test_row_position": position,
        "target": target,
        "baseline": baseline_kind,
        "score": "logit",
        "dtype": "float64",
        "local_completeness_control": local_completeness,
        "token_count": int(batch.lengths[0]),
        "unique_gradient_evaluations": len(cache),
        "output_delta": delta,
        "float64_midpoint_128_convergence_delta": float(
            np.mean([point[2] for point in scan[1::2]]) - delta
        ),
        "float32_float64_target_logit_difference": endpoint_difference,
        "finite_difference_checks": fd,
        "uniform_scan": scan,
        "runs": runs,
        "max_token_difference_between_tolerances": token_difference,
        "diagnostic_passed": (
            all(r["quadrature"]["converged"] and abs(r["convergence_delta"]) <= 0.01 for r in runs)
            and token_difference <= 0.001
            and endpoint_difference <= 1e-4
            and max(r["relative_difference"] for r in fd) <= 0.001
        ),
    }


def main():
    """Run the fixed first three test rows of the verified PolEmo2 scratch seed42."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--local-completeness", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--baseline", choices=["pad", "unk"], default="pad")
    args = parser.parse_args()
    root = ROOT / "results/large/bilstm_training_received_41462daecf32"
    receipt = json.loads(
        (ROOT / "results/bilstm_trained_models_smoke_verification.json").read_text()
    )
    spec = next(r for r in receipt["models"] if r["variant"] == "polemo2--bilstm--text--scratch")
    checkpoint = root / spec["checkpoint"]
    if fingerprint(checkpoint) != spec["checkpoint_fingerprint"]:
        raise ValueError("Checkpoint fingerprint differs from verified receipt")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    frame = pd.read_parquet(root / "data/processed/polemo2/test.parquet")
    records = []
    for row in args.rows:
        if row < 0 or row >= len(frame):
            raise ValueError("Invalid diagnostic row")
        # Reload for each example so float32/float64 parity is independently measured.
        model = BiLSTMPredictProba.load(checkpoint, device=torch.device("cpu"))
        records.append(
            diagnose(
                model,
                frame.text.iloc[row],
                row,
                local_completeness=args.local_completeness,
                baseline_kind=args.baseline,
            )
        )
    proof = {
        "variant": spec["variant"],
        "checkpoint_fingerprint": fingerprint(checkpoint),
        "run_id": spec["run_id"],
        "method": (
            "diagnostic_adaptive_simpson_float64_local_completeness"
            if args.local_completeness
            else "diagnostic_adaptive_simpson_float64"
        ),
        "scope": "fixed test rows; heuristic error estimates; production protocol unchanged",
        "records": records,
        "all_diagnostics_passed": all(r["diagnostic_passed"] for r in records),
    }
    stem = "bilstm_ig_path_local_control" if args.local_completeness else "bilstm_ig_path"
    if args.baseline != "pad":
        stem += "_" + args.baseline
    (ROOT / f"results/{stem}_diagnostic.json").write_text(
        json.dumps(proof, indent=2, allow_nan=False) + "\n"
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scan = np.array(records[0]["uniform_scan"])
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    axes[0].plot(scan[:, 0], scan[:, 1])
    axes[0].set_ylabel("Target logit")
    axes[1].plot(scan[:, 0], scan[:, 2])
    axes[1].set_ylabel("Directional derivative")
    axes[1].set_yscale("symlog", linthresh=10)
    for ax in axes:
        ax.set_xlabel(f"Interpolation alpha: {args.baseline.upper()} (0) to input (1)")
        ax.grid(alpha=0.2)
    fig.suptitle(
        f"PolEmo2 scratch / seed42 / test row {args.rows[0]} / {args.baseline.upper()}\n"
        "Float64 scan at 257 points; narrow peaks may lie between samples"
    )
    directory = ROOT / "results/figures/bilstm-training"
    for extension in ("png", "pdf"):
        fig.savefig(directory / f"{stem}.{extension}", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
