"""Replay audited IG records through an explicit unavailable-result contract."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.ig_outcomes import (
    audited_outcome,
    evaluate_accepted,
    paired_accepted_ids,
    summarize_outcomes,
)
from neural.bilstm_ig_validation import fingerprint

POLICY_ID = "ig_audited_outcomes_v1"


def load(path):
    """Read a local JSON object without rewriting its source."""
    return json.loads(path.read_text())


def replay(plan_name, analysis_name, proof_name, family, *, refined):
    """Bind the prior audit receipt, inventory and per-case verdict before normalization."""
    plan_path = ROOT / "results" / plan_name
    analysis_path = ROOT / "results" / analysis_name
    proof_path = ROOT / "results" / proof_name
    plan, analysis, proof = load(plan_path), load(analysis_path), load(proof_path)
    if not analysis["complete"] or not proof["complete"]:
        raise ValueError("Only complete audited campaigns are supported by this replay")
    if fingerprint(analysis_path) != proof["analysis_fingerprint"]:
        raise ValueError("Audited analysis changed")
    if fingerprint(plan_path) != analysis["inputs"]["plan"]:
        raise ValueError("Audited plan changed")
    campaign_id = plan["pilot_id"]
    if analysis.get("pilot_id", analysis.get("campaign_id")) != campaign_id:
        raise ValueError("Audited campaign identity differs")
    directory = ROOT / "results/large" / family / campaign_id
    index_path = directory / "latest.json"
    index = load(index_path)
    if (
        index["pilot_id"] != campaign_id
        or not index["all_cases_attempted"]
        or len(analysis["cases"]) != len(plan["jobs"])
        or len(index["files"]) != len(plan["jobs"])
        or analysis["inputs"]["index"] != fingerprint(index_path)
    ):
        raise ValueError("Audited inventory or index differs")
    outcomes, rows = [], []
    groups = defaultdict(list)
    for slot, (job, row) in enumerate(zip(plan["jobs"], analysis["cases"], strict=True)):
        path = directory / f"case-{slot}.json"
        if fingerprint(path) != index["files"][path.name]:
            raise ValueError("Raw case changed")
        record = load(path)
        if (
            record["pilot_id"] != campaign_id
            or record["source_job"] != job
            or record["runtime"] != plan["runtime"]
            or row["slot"] != slot
            or row["status"] != record["status"]
        ):
            raise ValueError("Audited case identity differs")
        result = record.get("result")
        passed = result["diagnostic_passed"] if result else False
        if type(passed) is not bool or passed != row["passed"]:
            raise ValueError("Audited verdict differs")
        failures = []
        scores = None
        if result is not None:
            scores = result["runs"][-1]["token_attributions"] if result["runs"] else None
            if refined:
                if result != row["result"]:
                    raise ValueError("Audited refinement trace differs")
                if not passed:
                    failures = [result["stop_reason"]]
                    failures += [k for k, v in result["controls"].items() if v is False]
                    if result["pair_history"]:
                        last = result["pair_history"][-1]
                        failures += [k for k, v in last["checks"].items() if v is False]
                        if last["reference_pass"] is False:
                            failures.append("converged_simpson_reference")
            else:
                failures = row["failed_checks"]
                if result["failed_checks"] != failures:
                    raise ValueError("Audited failed checks differ")
        outcome = audited_outcome(
            job["job_id"],
            campaign_id,
            execution_status=record["status"],
            passed=passed,
            scores=scores,
            failures=failures,
        )
        # This exercises access control only, not comp/suff or another scientific metric.
        accessible_count = evaluate_accepted(outcome, len)
        if (accessible_count is not None) != passed:
            raise ValueError("Quantitative score gate differs from audited verdict")
        outcomes.append(outcome)
        groups[(row["variant"], row["seed"])].append(outcome)
        rows.append(
            {
                "case_id": outcome.case_id,
                "variant": row["variant"],
                "seed": row["seed"],
                "example_index": row["example_index"],
                "status": outcome.status,
                "reasons": outcome.reasons,
                "diagnostic_metric_eligible": passed,
                "accessible_score_count": accessible_count,
                "source": path.relative_to(ROOT).as_posix(),
                "source_fingerprint": fingerprint(path),
            }
        )
    planned_ids = [j["job_id"] for j in plan["jobs"]]
    return outcomes, {
        "campaign_id": campaign_id,
        "source_plan": fingerprint(plan_path),
        "source_analysis": fingerprint(analysis_path),
        "source_audit_receipt": fingerprint(proof_path),
        "coverage": summarize_outcomes(planned_ids, outcomes, protocol_id=campaign_id),
        "by_variant_seed": [
            {
                "variant": variant,
                "seed": seed,
                **summarize_outcomes([o.case_id for o in items], items, protocol_id=campaign_id),
            }
            for (variant, seed), items in sorted(groups.items())
        ],
        "cases": rows,
    }


def main():
    """Create a read-only diagnostic replay; never launch a model or regrade cases."""
    fixed, fixed_report = replay(
        "bilstm_ig_gauss_B_validation_plan.json",
        "bilstm_ig_gauss_B_validation_analysis.json",
        "bilstm_ig_gauss_B_analysis_verification.json",
        "bilstm_ig_gauss_B_validation",
        refined=False,
    )
    refined, refined_report = replay(
        "bilstm_ig_refinement_pilot_plan.json",
        "bilstm_ig_refinement_pilot_analysis.json",
        "bilstm_ig_refinement_pilot_verification.json",
        "bilstm_ig_refinement_pilot",
        refined=True,
    )
    selected_ids = [o.case_id for o in refined]
    selected_fixed = [o for o in fixed if o.case_id in selected_ids]
    if len(selected_fixed) != len(refined):
        raise ValueError("Paired source IDs differ")
    report = {
        "policy_id": POLICY_ID,
        "production_protocol_adopted": False,
        "existing_runner_changed": False,
        "new_model_measurements": False,
        "scientific_metrics_computed": False,
        "source_case_verdicts_changed": False,
        "interpretation": (
            "numerical gate replay on purposive validation inputs; not population coverage"
        ),
        "campaigns": [fixed_report, refined_report],
        "paired_selected_five": {
            "planned": len(selected_ids),
            "fixed_coverage": summarize_outcomes(
                selected_ids, selected_fixed, protocol_id=selected_fixed[0].protocol_id
            ),
            "refined_coverage": refined_report["coverage"],
            "common_accepted_ids": paired_accepted_ids(selected_ids, [selected_fixed, refined]),
            "interpretation": "posthoc selected inputs; no metric contrast computed",
        },
        "implementation": {
            name: fingerprint(ROOT / name)
            for name in ("eval/ig_outcomes.py", "scripts/prepare_bilstm_ig_outcomes.py")
        },
    }
    output = ROOT / "results/bilstm_ig_outcome_policy_replay.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "coverage": [c["coverage"] for c in report["campaigns"]],
                "paired_common_accepted": len(
                    report["paired_selected_five"]["common_accepted_ids"]
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
