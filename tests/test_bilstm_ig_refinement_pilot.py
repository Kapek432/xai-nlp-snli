"""The difficult-case pilot must use the five exact predeclared model/seed/rank tuples."""

import json
from pathlib import Path

from scripts.pilot_bilstm_ig_refinement import SELECTION, select_jobs


def test_refinement_pilot_selection_is_exact_and_contains_controls():
    root = Path(__file__).resolve().parents[1]
    base = json.loads((root / "results/bilstm_ig_validation_plan.json").read_text())
    campaign = json.loads((root / "results/bilstm_ig_gauss_B_validation_plan.json").read_text())
    jobs = select_jobs(base, campaign)
    actual = [
        (
            base["models"][j["model_index"]]["variant"],
            base["models"][j["model_index"]]["seed"],
            j["example_index"],
        )
        for j in jobs
    ]
    assert actual == [x[:3] for x in SELECTION]
    assert len({j["job_id"] for j in jobs}) == 5 and all(j["baseline"] == "pad" for j in jobs)
