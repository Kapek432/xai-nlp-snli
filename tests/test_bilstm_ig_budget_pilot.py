"""The exploratory calibration must not change seed, baseline or cohort endpoints."""

import json
from pathlib import Path

from scripts.pilot_bilstm_ig_budget import select_jobs


def test_pilot_uses_only_predeclared_four_cases():
    plan = json.loads(
        (Path(__file__).resolve().parents[1] / "results/bilstm_ig_validation_plan.json").read_text()
    )
    jobs = select_jobs(plan)
    assert len(jobs) == 4 and len({j["job_id"] for j in jobs}) == 4
    selected = [
        (
            plan["models"][j["model_index"]]["variant"],
            plan["models"][j["model_index"]]["seed"],
            j["example_index"],
            j["baseline"],
        )
        for j in jobs
    ]
    assert selected == [
        ("cdsc_e--bilstm--b--fasttext", 42, 0, "pad"),
        ("cdsc_e--bilstm--b--fasttext", 42, 5, "pad"),
        ("snli--bilstm--b--glove", 42, 0, "pad"),
        ("snli--bilstm--b--glove", 42, 5, "pad"),
    ]
