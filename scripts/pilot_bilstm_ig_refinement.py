"""Bounded fresh-compute pilot for a predeclared Gauss resolution ladder."""

from __future__ import annotations

import argparse
import json
import math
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
from explain.gauss_refinement_diagnostic import refinement_pair
from neural.bilstm import BiLSTMPredictProba
from neural.bilstm_ig_validation import digest, fingerprint, verify_plan
from scripts.ig_pilot_controller import run_cases
from scripts.pilot_bilstm_ig_budget import PLAN_PATH as BUDGET_PATH
from scripts.pilot_bilstm_ig_budget import verify as verify_budget
from scripts.pilot_bilstm_ig_gauss import PLAN_PATH as GAUSS_PATH
from scripts.pilot_bilstm_ig_gauss import verify as verify_gauss
from scripts.run_bilstm_ig_gauss_validation import PLAN_PATH as B_PATH
from scripts.run_bilstm_ig_gauss_validation import verify as verify_b

PLAN_PATH = ROOT / "results/bilstm_ig_refinement_pilot_plan.json"
SELECTION = (
    ("cdsc_e--bilstm--b--fasttext", 42, 0, "positive_control"),
    ("cdsc_e--bilstm--b--fasttext", 42, 1, "borderline_token_stability"),
    ("snli--bilstm--b--scratch", 43, 1, "fine_completeness_failure_short"),
    ("snli--bilstm--b--scratch", 42, 5, "largest_token_disagreement"),
    ("snli--bilstm--b--scratch", 44, 5, "fine_completeness_failure_long"),
)


def select_jobs(base, campaign):
    """Select the five stated controls before any refined measurements."""
    selected = []
    for variant, seed, rank, reason in SELECTION:
        selected.append(
            next(
                job
                for job in campaign["jobs"]
                if base["models"][job["model_index"]]["variant"] == variant
                and base["models"][job["model_index"]]["seed"] == seed
                and job["example_index"] == rank
            )
        )
    if len({j["job_id"] for j in selected}) != 5:
        raise ValueError("Pilot cases must be distinct")
    return selected


def prepare(base, gauss, campaign):
    """Freeze a fresh-compute study; only the adaptive acceptance window changes."""
    source = ROOT / "results/large/bilstm_ig_gauss_B_validation" / campaign["pilot_id"]
    index = json.loads((source / "latest.json").read_text())
    if not index["all_cases_attempted"]:
        raise ValueError("Source B validation unfinished")
    jobs = select_jobs(base, campaign)
    source_slots = [campaign["jobs"].index(job) for job in jobs]
    core = {
        "protocol_id": "bilstm_ig_refinement_pilot_v1",
        "source_campaign_id": campaign["pilot_id"],
        "runtime": gauss["runtime"],
        "captum_version": gauss["captum_version"],
        "baseline": "pad",
        "dtype": "float64",
        "case_timeout_seconds": 180,
        "levels": [256, 512, 1024, 2048, 4096],
        "minimum_fine_steps": 1024,
        "acceptance_window": "last two consecutive levels; early failures retained in history",
        "stop_policy": (
            "first qualifying pair and all controls pass; otherwise max resolution or timeout"
        ),
        "criteria": gauss["criteria"],
        "captum_parity": gauss["captum_parity"],
        "captum_reference_steps": 256,
        "converged_simpson_reference_token_tolerance": gauss[
            "converged_simpson_reference_token_tolerance"
        ],
        "fresh_measurements_only": True,
        "protocol_adopted": False,
        "selection_reasons": [r[3] for r in SELECTION],
        "jobs": jobs,
        "source_slots": source_slots,
        "source_index_fingerprint": fingerprint(source / "latest.json"),
        "source_case_files": {
            f"case-{i}.json": index["files"][f"case-{i}.json"] for i in source_slots
        },
        "source_files": {
            name: fingerprint(ROOT / name)
            for name in (
                "scripts/pilot_bilstm_ig_refinement.py",
                "explain/gauss_refinement_diagnostic.py",
            )
        },
        "interpretation": (
            "exploratory difficult-case pilot; not global validation or original-verdict regrading"
        ),
    }
    pilot = {"pilot_id": digest(core), **core}
    if PLAN_PATH.exists() and json.loads(PLAN_PATH.read_text()) != pilot:
        raise ValueError("Different refinement plan exists; preserve it before a new version")
    _write_json(PLAN_PATH, pilot)
    return pilot


def verify(pilot, campaign):
    """Reject source, runtime, criterion or frozen-case drift."""
    if digest({k: v for k, v in pilot.items() if k != "pilot_id"}) != pilot["pilot_id"]:
        raise ValueError("Refinement identity differs")
    if (
        pilot["source_campaign_id"] != campaign["pilot_id"]
        or pilot["runtime"] != campaign["runtime"]
    ):
        raise ValueError("Refinement source context differs")
    for key in ("criteria", "captum_parity", "captum_version"):
        if pilot[key] != campaign[key]:
            raise ValueError("Refinement control criteria changed")
    source = ROOT / "results/large/bilstm_ig_gauss_B_validation" / campaign["pilot_id"]
    if fingerprint(source / "latest.json") != pilot["source_index_fingerprint"]:
        raise ValueError("Source index changed")
    for name, expected in pilot["source_case_files"].items():
        if Path(name).name != name or fingerprint(source / name) != expected:
            raise ValueError("Source case changed")
    for name, expected in pilot["source_files"].items():
        if fingerprint(ROOT / name) != expected:
            raise ValueError("Refinement source changed")


def measure(model, item, pilot, reference):
    """Measure the entire ladder and controls inside one externally timed worker."""
    batch = model.encode_for_attribution([item])
    actual, baseline = model.attribution_embeddings(batch)
    with torch.no_grad():
        original = model.attribution_logits(actual, batch)[0].numpy()
    target = int(original.argmax())
    model.model.double()
    actual, baseline = model.attribution_embeddings(batch)
    displacement = actual - baseline

    def forward(x):
        return model.attribution_logits(x, batch)[:, target]

    def value(alpha):
        with torch.no_grad():
            return float(forward(baseline + alpha * displacement)[0])

    output_delta = value(1.0) - value(0.0)
    prediction_difference = abs(value(1.0) - float(original[target]))
    derivative_cache = {}

    def derivative(alpha):
        if alpha not in derivative_cache:
            x = (baseline + alpha * displacement).detach().requires_grad_()
            score = forward(x)[0]
            g = torch.autograd.grad(score, x)[0]
            derivative_cache[alpha] = (float(score.detach()), float((g * displacement).sum()))
        return derivative_cache[alpha][1]

    for alpha in np.linspace(0, 1, 257):
        derivative(float(alpha))
    peak = max(derivative_cache, key=lambda alpha: abs(derivative_cache[alpha][1]))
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
    c = pilot["criteria"]
    controls = {
        "prediction_precision_parity": prediction_difference <= c["float32_float64_original_logit"],
        "finite_difference": max(q["relative_difference"] for q in finite)
        <= c["finite_difference_relative"],
    }
    captum_raw = (
        IntegratedGradients(forward)
        .attribute(
            actual, baselines=baseline, n_steps=256, method="gausslegendre", internal_batch_size=1
        )
        .detach()
    )
    runs = []
    pair_history = []
    selected = None
    stop_reason = "max_resolution"
    parity_difference = None
    reference_tokens = (
        np.asarray(reference["result"]["runs"][-1]["token_attributions"])
        if reference.get("result", {}).get("diagnostic_passed")
        else None
    )
    reference_difference = None
    for steps in pilot["levels"]:
        print(json.dumps({"event": "level_started", "n_steps": steps}), flush=True)
        started = perf_counter()
        raw = integrate_gauss(forward, actual, baseline, steps)
        tokens = raw.sum(-1)[0].numpy()
        delta = float(raw.sum()) - output_delta
        if not np.isfinite(tokens).all() or not math.isfinite(delta):
            stop_reason = "nonfinite_attributions"
            break
        runs.append(
            {
                "n_steps": steps,
                "token_attributions": tokens.tolist(),
                "attribution_sum": float(raw.sum()),
                "convergence_delta": delta,
                "wall_seconds": perf_counter() - started,
            }
        )
        if steps == 256:
            controls["captum_parity"] = bool(
                torch.allclose(raw, captum_raw, **pilot["captum_parity"])
            )
            parity_difference = float((raw - captum_raw).abs().max())
        pair = refinement_pair(
            runs,
            minimum_fine_steps=pilot["minimum_fine_steps"],
            completeness_tolerance=c["absolute_logit_completeness"],
            token_tolerance=c["token_stability"],
        )
        reference_difference = (
            None if reference_tokens is None else float(np.max(np.abs(tokens - reference_tokens)))
        )
        reference_pass = (
            reference_difference is None
            or reference_difference <= pilot["converged_simpson_reference_token_tolerance"]
        )
        pair_history.append(
            {
                **pair,
                "reference_max_difference": reference_difference,
                "reference_pass": reference_pass,
            }
        )
        print(
            json.dumps(
                {
                    "event": "level_completed",
                    "n_steps": steps,
                    "convergence_delta": delta,
                    "pair": pair,
                    "reference_pass": reference_pass,
                }
            ),
            flush=True,
        )
        if not all(controls.values()):
            stop_reason = "control_failure"
            break
        if pair["passed"] and reference_pass:
            selected = steps
            stop_reason = "criteria_met"
            break
    return {
        "baseline": "pad",
        "source_split": "val",
        "rule": "gausslegendre_refinement",
        "target": target,
        "output_delta": output_delta,
        "prediction_precision_difference": prediction_difference,
        "controls": controls,
        "captum_max_raw_difference": parity_difference,
        "finite_difference_checks": finite,
        "runs": runs,
        "pair_history": pair_history,
        "selected_steps": selected,
        "stop_reason": stop_reason,
        "converged_simpson_max_token_difference": reference_difference,
        "diagnostic_passed": selected is not None and all(controls.values()),
        "scheduled_rule_gradient_steps": sum(r["n_steps"] for r in runs),
        "diagnostic_unique_gradient_points": len(derivative_cache),
    }


def execute_worker(pilot, base, budget, slot, output):
    """Use original frozen model/data bytes; never reuse measured level vectors."""
    job = pilot["jobs"][slot]
    spec = base["models"][job["model_index"]]
    example = base["cohorts"][spec["dataset"]]["examples"][job["example_index"]]
    checkpoint = ROOT / base["restored_root"] / spec["checkpoint"]
    if fingerprint(checkpoint) != spec["checkpoint_fingerprint"]:
        raise ValueError("Checkpoint changed")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = BiLSTMPredictProba.load(checkpoint, device=torch.device("cpu"))
    if model.run_id != spec["run_id"] or model.dataset_id != spec["dataset"]:
        raise ValueError("Model identity differs")
    reference = {}
    for i, source_job in enumerate(budget["jobs"]):
        if source_job == job:
            reference = json.loads(
                (
                    ROOT
                    / "results/large/bilstm_ig_budget_pilot"
                    / budget["pilot_id"]
                    / f"case-{i}.json"
                ).read_text()
            )
            break
    item = example["input"]
    item = tuple(item) if isinstance(item, list) else item
    result = measure(model, item, pilot, reference)
    result["validation_row_position"] = example["source_position"]
    _write_json(output, result)


def main():
    """Prepare or run only the five selected refinements under hard case deadlines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--worker-slot", type=int)
    parser.add_argument("--worker-output", type=Path)
    args = parser.parse_args()
    base = json.loads((ROOT / "results/bilstm_ig_validation_plan.json").read_text())
    budget = json.loads(BUDGET_PATH.read_text())
    gauss = json.loads(GAUSS_PATH.read_text())
    campaign = json.loads(B_PATH.read_text())
    verify_plan(base, ROOT)
    verify_budget(budget, base)
    verify_gauss(gauss, base, budget)
    verify_b(campaign, base, gauss)
    pilot = prepare(base, gauss, campaign) if args.prepare else json.loads(PLAN_PATH.read_text())
    verify(pilot, campaign)
    if pilot["jobs"] != select_jobs(base, campaign):
        raise ValueError("Selected cases differ")
    if args.worker_slot is not None:
        if args.worker_slot not in range(5) or args.worker_output is None:
            parser.error("worker needs slot 0..4 and output")
        execute_worker(pilot, base, budget, args.worker_slot, args.worker_output)
    elif args.run:
        run_cases(
            pilot,
            base,
            ROOT / "results/large/bilstm_ig_refinement_pilot" / pilot["pilot_id"],
            Path(__file__).resolve(),
            ROOT,
        )
    else:
        print(json.dumps({"pilot_id": pilot["pilot_id"], "planned_cases": 5}))


if __name__ == "__main__":
    main()
