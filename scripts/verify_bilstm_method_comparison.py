"""Strict final audit of every method record and descriptive paired comparison."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural.bilstm_ig_validation import fingerprint
from scripts.compare_bilstm_xai_methods import (
    PLAN_PATH,
    build_plan,
    load,
    source_inputs,
    state,
    summarize,
    validate_recorded,
)


def main():
    """Audit raw records, recreate every summary and optionally check a no-work resume."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-resume", action="store_true")
    args = parser.parse_args()
    base, diagnostic, words, receipt_path = source_inputs()
    plan = load(PLAN_PATH)
    if plan != build_plan(diagnostic, words, receipt_path):
        raise ValueError("Final comparison source or plan changed")
    directory = ROOT / "results/large/bilstm_method_comparison" / plan["plan_id"]
    index_path = directory / "latest.json"
    index = load(index_path)
    if not index["complete"] or index["saved_jobs"] != 1170:
        raise ValueError("Comparison queue is unfinished")
    conditions = {c["id"]: c for c in plan["conditions"]}
    records = {}
    for job in plan["jobs"]:
        path = directory / f"case-{job['job_id']}.json"
        if fingerprint(path) != index["files"][path.name]:
            raise ValueError("Final comparison raw case changed")
        record = load(path)
        validate_recorded(
            record, job, conditions[job["condition_id"]], plan, words[job["source_slot"]]
        )
        records[job["job_id"]] = record
    if len(index["files"]) != 1170 or {p.name for p in directory.glob("case-*.json")} != set(
        index["files"]
    ):
        raise ValueError("Final comparison inventory differs")
    expected_state = state(plan, records)
    if any(index[k] != v for k, v in expected_state.items()):
        raise ValueError("Final comparison index verdict differs")
    report_path = ROOT / "results/bilstm_method_comparison_analysis.json"
    expected = summarize(plan, records)
    expected["inputs"] = {"plan": fingerprint(PLAN_PATH), "index": fingerprint(index_path)}
    if load(report_path) != expected:
        raise ValueError("Final summary or paired contrasts differ from raw records")
    assert len(expected["conditions"]) == 1950 and len(expected["paired_contrasts"]) == 1800
    assert expected["metric_rows"] == 11610
    assert sum(c["n_common"] for c in expected["paired_contrasts"]) == 9720
    checkpoint_count = 0
    for model_index in {w["job"]["model_index"] for w in words.values()}:
        model = base["models"][model_index]
        path = ROOT / base["restored_root"] / model["checkpoint"]
        if fingerprint(path) != model["checkpoint_fingerprint"]:
            raise ValueError("Final comparison checkpoint changed")
        checkpoint_count += 1
    index_before, report_before = fingerprint(index_path), fingerprint(report_path)
    if args.check_resume:
        command = [
            sys.executable,
            "scripts/compare_bilstm_xai_methods.py",
            "--run",
            "--max-new-cases",
            "0",
        ]
        process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
        if (
            "reference_started" in process.stdout
            or fingerprint(index_path) != index_before
            or fingerprint(report_path) != report_before
        ):
            raise ValueError("Complete comparison resume changed the publication")
        if any(fingerprint(directory / name) != info for name, info in index["files"].items()):
            raise ValueError("Complete comparison resume changed raw records")
    proof = {
        "plan_id": plan["plan_id"],
        "complete": True,
        "raw_records_audited": 1170,
        "source_IG_imports_preserved": 90,
        "reference_explanations_completed": 1080,
        "unavailable_IG_cases_preserved": 9,
        "metric_rows_audited": 11610,
        "summary_conditions_recomputed": 1950,
        "paired_contrasts_recomputed": 1800,
        "paired_case_condition_points_audited": 9720,
        "checkpoint_files_verified": checkpoint_count,
        "complete_resume_checked": args.check_resume,
        "plan_fingerprint": fingerprint(PLAN_PATH),
        "index_fingerprint": index_before,
        "analysis_fingerprint": report_before,
        "audit_source": fingerprint(Path(__file__)),
        "scope": "descriptive fixed-target paired diagnostics on purposive val inputs",
        "new_IG_computations": False,
        "production_protocol_adopted": False,
    }
    (ROOT / "results/bilstm_method_comparison_completion.json").write_text(
        json.dumps(proof, indent=2) + "\n"
    )
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
