"""The new diagnostic queue preserves every source model/seed/input case."""

import json
from pathlib import Path

from scripts.run_bilstm_ig_diagnostics import selected_jobs


def test_matrix_keeps_all_90_and_imports_all_five_without_success_selection():
    root = Path(__file__).resolve().parents[1] / "results"
    base = json.loads((root / "bilstm_ig_validation_plan.json").read_text())
    fixed = json.loads((root / "bilstm_ig_gauss_B_validation_plan.json").read_text())
    refinement = json.loads((root / "bilstm_ig_refinement_pilot_plan.json").read_text())
    jobs = selected_jobs(base, fixed, refinement)
    assert jobs[:5] == refinement["jobs"]
    assert len(jobs) == len({j["job_id"] for j in jobs}) == 90
    assert {j["job_id"] for j in jobs} == {j["job_id"] for j in fixed["jobs"]}
    lengths = [
        base["cohorts"][base["models"][j["model_index"]]["dataset"]]["examples"][
            j["example_index"]
        ]["raw_token_count"]
        for j in jobs[5:]
    ]
    assert lengths == sorted(lengths)
