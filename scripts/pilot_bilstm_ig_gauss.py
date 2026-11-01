"""Compare fixed Gauss-Legendre rules on the four frozen budget-pilot cases."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from captum.attr import IntegratedGradients

from common.runs import _write_json
from explain.gauss_diagnostic import integrate_gauss
from neural.bilstm import BiLSTMPredictProba
from neural.bilstm_ig_validation import digest, fingerprint, verify_plan
from scripts.ig_pilot_controller import run_cases
from scripts.pilot_bilstm_ig_budget import PLAN_PATH as BUDGET_PLAN_PATH
from scripts.pilot_bilstm_ig_budget import verify as verify_budget

PLAN_PATH = ROOT / "results/bilstm_ig_gauss_pilot_plan.json"


def prepare(base, budget):
    """Freeze the new rule and gates separately from Simpson's estimator criterion."""
    reference = ROOT / "results/large/bilstm_ig_budget_pilot" / budget["pilot_id"]
    index = json.loads((reference / "latest.json").read_text())
    if not index["all_cases_attempted"]:
        raise ValueError("Budget reference pilot unfinished")
    core = {
        "protocol_id": "bilstm_ig_gauss_pilot_v1",
        "source_plan_id": base["plan_id"],
        "reference_pilot_id": budget["pilot_id"],
        "runtime": budget["runtime"],
        "captum_version": importlib.metadata.version("captum"),
        "rule": "gausslegendre",
        "steps": [256, 1024],
        "captum_reference_steps": 256,
        "baseline": "pad",
        "dtype": "float64",
        "case_timeout_seconds": 180,
        "criteria": {
            k: v
            for k, v in base["protocol"]["criteria"].items()
            if k != "both_quadratures_must_converge"
        },
        "captum_parity": {"atol": 1e-5, "rtol": 1e-4},
        "converged_simpson_reference_token_tolerance": 0.001,
        "interpretation": (
            "new fixed-rule diagnostic gates, not the original Simpson success definition"
        ),
        "simpson_error_estimator_gate_applies": False,
        "protocol_adopted": False,
        "reference_documentation": "https://github.com/meta-pytorch/captum/blob/master/docs/extension/integrated_gradients.md",
        "source_files": {
            name: fingerprint(ROOT / name)
            for name in (
                "scripts/pilot_bilstm_ig_gauss.py",
                "scripts/ig_pilot_controller.py",
                "explain/gauss_diagnostic.py",
            )
        },
        "reference_index_fingerprint": fingerprint(reference / "latest.json"),
        "reference_case_files": index["files"],
        "jobs": budget["jobs"],
    }
    pilot = {"pilot_id": digest(core), **core}
    if PLAN_PATH.exists() and json.loads(PLAN_PATH.read_text()) != pilot:
        raise ValueError(
            "Different Gauss pilot already exists; preserve before preparing a new version"
        )
    _write_json(PLAN_PATH, pilot)
    return pilot


def verify(pilot, base, budget):
    """Bind source studies, reference integrals, Captum version and new source bytes."""
    if digest({k: v for k, v in pilot.items() if k != "pilot_id"}) != pilot["pilot_id"]:
        raise ValueError("Gauss pilot identity differs")
    if pilot["source_plan_id"] != base["plan_id"] or pilot["jobs"] != budget["jobs"]:
        raise ValueError("Gauss cohort differs from predeclared cases")
    if pilot["captum_version"] != importlib.metadata.version("captum"):
        raise ValueError("Captum version changed")
    for name, info in pilot["source_files"].items():
        if fingerprint(ROOT / name) != info:
            raise ValueError("Gauss source changed")
    directory = ROOT / "results/large/bilstm_ig_budget_pilot" / budget["pilot_id"]
    if fingerprint(directory / "latest.json") != pilot["reference_index_fingerprint"]:
        raise ValueError("Reference index changed")
    for name, info in pilot["reference_case_files"].items():
        if Path(name).name != name or fingerprint(directory / name) != info:
            raise ValueError("Reference case changed")


def measure(model, item, pilot, reference):
    """Measure both fixed rules, endpoint/gradient checks and Captum agreement."""
    batch = model.encode_for_attribution([item])
    actual, baseline = model.attribution_embeddings(batch)
    with torch.no_grad():
        original = model.attribution_logits(actual, batch)[0].numpy()
    target = int(original.argmax())
    model.model.double()
    actual, baseline = model.attribution_embeddings(batch)
    displacement = actual - baseline

    def forward(embedded):
        return model.attribution_logits(embedded, batch)[:, target]

    def value(alpha):
        with torch.no_grad():
            return float(forward(baseline + alpha * displacement)[0])

    with torch.no_grad():
        output_delta = float((forward(actual) - forward(baseline))[0])
    runs = []
    raws = []
    for steps in pilot["steps"]:
        started = perf_counter()
        raw = integrate_gauss(forward, actual, baseline, steps)
        tokens = raw.sum(-1)[0].numpy()
        raws.append(raw)
        runs.append(
            {
                "n_steps": steps,
                "token_attributions": tokens.tolist(),
                "attribution_sum": float(raw.sum()),
                "convergence_delta": float(raw.sum()) - output_delta,
                "wall_seconds": perf_counter() - started,
            }
        )
        print(f"Gauss {steps}: delta={runs[-1]['convergence_delta']}", flush=True)
    reference_raw, reference_delta = IntegratedGradients(forward).attribute(
        actual,
        baselines=baseline,
        n_steps=pilot["captum_reference_steps"],
        method="gausslegendre",
        internal_batch_size=1,
        return_convergence_delta=True,
    )
    reference_raw = reference_raw.detach()
    parity = bool(torch.allclose(raws[0], reference_raw, **pilot["captum_parity"]))
    derivative_cache = {}

    def derivative(alpha):
        if alpha not in derivative_cache:
            embedded = (baseline + alpha * displacement).detach().requires_grad_()
            score = forward(embedded)[0]
            gradient = torch.autograd.grad(score, embedded)[0]
            derivative_cache[alpha] = (
                float(score.detach()),
                float((gradient * displacement).sum()),
            )
        return derivative_cache[alpha][1]

    scan = []
    for alpha in np.linspace(0, 1, 257):
        alpha = float(alpha)
        g = derivative(alpha)
        scan.append([alpha, derivative_cache[alpha][0], g])
    peak = max(scan, key=lambda r: abs(r[2]))[0]
    finite = []
    for alpha in (0.01, peak, 0.5, 0.99):
        g = derivative(alpha)
        fd = (value(alpha + 1e-7) - value(alpha - 1e-7)) / 2e-7
        finite.append(
            {
                "alpha": alpha,
                "autograd": g,
                "finite_difference": fd,
                "relative_difference": abs(g - fd) / max(1.0, abs(g)),
            }
        )
    stability = float(
        np.max(
            np.abs(
                np.array(runs[0]["token_attributions"]) - np.array(runs[1]["token_attributions"])
            )
        )
    )
    prediction_difference = abs(value(1.0) - float(original[target]))
    simpson_difference = None
    if reference.get("result", {}).get("diagnostic_passed"):
        simpson_tokens = np.array(reference["result"]["runs"][-1]["token_attributions"])
        simpson_difference = float(
            np.max(np.abs(np.array(runs[-1]["token_attributions"]) - simpson_tokens))
        )
    criteria = pilot["criteria"]
    checks = {
        "completeness_both": all(
            abs(r["convergence_delta"]) <= criteria["absolute_logit_completeness"] for r in runs
        ),
        "token_stability": stability <= criteria["token_stability"],
        "prediction_precision_parity": prediction_difference
        <= criteria["float32_float64_original_logit"],
        "finite_difference": max(r["relative_difference"] for r in finite)
        <= criteria["finite_difference_relative"],
        "captum_parity": parity,
        "converged_simpson_reference": None
        if simpson_difference is None
        else simpson_difference <= pilot["converged_simpson_reference_token_tolerance"],
    }
    return {
        "rule": "gausslegendre",
        "target": target,
        "baseline": "pad",
        "source_split": "val",
        "token_count": int(batch.lengths[0]),
        "output_delta": output_delta,
        "runs": runs,
        "token_stability": stability,
        "prediction_precision_difference": prediction_difference,
        "finite_difference_checks": finite,
        "uniform_scan": scan,
        "captum_max_raw_difference": float((raws[0] - reference_raw).abs().max()),
        "captum_delta": float(reference_delta[0]),
        "captum_reference_steps": pilot["captum_reference_steps"],
        "converged_simpson_max_token_difference": simpson_difference,
        "checks": checks,
        "diagnostic_passed": all(v for v in checks.values() if v is not None),
        "failed_checks": [k for k, v in checks.items() if v is False],
        "scheduled_rule_gradient_steps": sum(pilot["steps"]),
        "scheduled_captum_gradient_steps": pilot["captum_reference_steps"],
        "diagnostic_scan_unique_gradient_points": len(derivative_cache),
    }


def execute_worker(pilot, base, budget, slot, output):
    """Load the same verified CPU checkpoint and fixed validation input."""
    job = pilot["jobs"][slot]
    spec = base["models"][job["model_index"]]
    example = base["cohorts"][spec["dataset"]]["examples"][job["example_index"]]
    path = ROOT / base["restored_root"] / spec["checkpoint"]
    if fingerprint(path) != spec["checkpoint_fingerprint"]:
        raise ValueError("Checkpoint changed")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = BiLSTMPredictProba.load(path, device=torch.device("cpu"))
    if model.run_id != spec["run_id"] or model.dataset_id != spec["dataset"]:
        raise ValueError("Loaded checkpoint identity differs")
    reference = json.loads(
        (
            ROOT / "results/large/bilstm_ig_budget_pilot" / budget["pilot_id"] / f"case-{slot}.json"
        ).read_text()
    )
    item = example["input"]
    item = tuple(item) if isinstance(item, list) else item
    result = measure(model, item, pilot, reference)
    result["validation_row_position"] = example["source_position"]
    _write_json(output, result)


def main():
    """Prepare or execute a separate bounded pilot; no production defaults change."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--worker-slot", type=int)
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    base = json.loads((ROOT / "results/bilstm_ig_validation_plan.json").read_text())
    budget = json.loads(BUDGET_PLAN_PATH.read_text())
    verify_plan(base, ROOT)
    verify_budget(budget, base)
    pilot = prepare(base, budget) if args.prepare else json.loads(PLAN_PATH.read_text())
    verify(pilot, base, budget)
    if args.worker_slot is not None:
        if args.worker_slot not in range(4) or args.worker_output is None:
            parser.error("Worker requires slot 0..3 and output")
        execute_worker(pilot, base, budget, args.worker_slot, args.worker_output)
    elif args.run:
        run_cases(
            pilot,
            base,
            ROOT / "results/large/bilstm_ig_gauss_pilot" / pilot["pilot_id"],
            Path(__file__).resolve(),
            ROOT,
        )
    else:
        print(json.dumps({"pilot_id": pilot["pilot_id"], "planned_cases": 4}))


if __name__ == "__main__":
    main()
