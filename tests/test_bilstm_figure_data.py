"""Every plotted mean must use the same checked IG cohort, including reference curves."""

from copy import deepcopy

import pytest

from eval.bilstm_figure_data import build_group
from eval.bilstm_method_comparison import paired_contrast


@pytest.fixture
def source():
    conditions = [
        {"id": "ig", "method": "ig", "seed": None},
        {"id": "random_101", "method": "random", "seed": 101},
        {"id": "random_102", "method": "random", "seed": 102},
    ]
    settings = {"removals": ["delete", "mask"], "k_percents": [1, 5, 10, 20, 50]}
    records = []
    for condition in conditions:
        vals = {
            "ig": [0.2, 0.4, 0.1],
            "random_101": [0.1, 0.3, 0.8],
            "random_102": [0.4, 0.6, 0.8],
        }[condition["id"]]
        for i, (case_id, value) in enumerate(zip(["a", "b", "c"], vals, strict=True)):
            available = condition["id"] != "ig" or case_id != "c"
            record = {
                "context": {
                    "variant": "snli--bilstm--b--scratch",
                    "seed": 42,
                    "dataset": "snli",
                    "run_id": "run",
                    "checkpoint": {},
                    "target": 1,
                    "input_digest": case_id,
                },
                "condition": condition,
                "job": {"source_case_id": case_id},
                "status": "completed" if available else "unavailable",
                "ig_numerical_status": "accepted" if available else "numerical_failure",
            }
            record["evaluation"] = {
                "explanation": {
                    "attributions": [{"word": "kot", "segment": "premise", "start": 0, "end": 3}]
                },
                "metric_rows": [
                    {
                        "removal": r,
                        "k_percent": k,
                        "original_target_probability": 0.95,
                        "comprehensiveness": value + k * 0.001,
                        "sufficiency": -value,
                    }
                    for r in settings["removals"]
                    for k in settings["k_percents"]
                ],
            }
            records.append(record)
    by = {
        c["id"]: {
            r["job"]["source_case_id"]: r
            for r in records
            if r["condition"] == c and r["status"] == "completed"
        }
        for c in conditions
    }
    originals = {}
    for condition in conditions[1:]:
        for removal in settings["removals"]:
            for k in settings["k_percents"]:
                originals[("snli--bilstm--b--scratch", 42, condition["id"], removal, k)] = (
                    paired_contrast(by["ig"], by[condition["id"]], removal=removal, k=k)
                )
    return records, conditions, originals, settings


def build(source):
    return build_group(*source, planned=3)


def test_reference_curve_excludes_unavailable_ig_input_and_keeps_seeds_separate(source):
    group = build(source)
    assert (
        group["common_case_ids"] == ["a", "b"]
        and group["n_common"] == 2
        and group["n_planned"] == 3
    )
    curves = {c["condition"]["id"]: c for c in group["curves"] if c["removal"] == "delete"}
    assert curves["random_101"]["points"][0]["means"]["comprehensiveness"] == pytest.approx(0.201)
    assert curves["random_102"]["points"][0]["means"]["comprehensiveness"] == pytest.approx(0.501)
    assert curves["random_101"]["points"][0]["values"]["comprehensiveness"] == [0.101, 0.301]
    assert len(group["contrasts_at_20"]) == 4


@pytest.mark.parametrize(
    "change", ["ids", "target", "reference_missing", "grid", "duplicate", "training_seed"]
)
def test_plot_does_not_silently_change_cohort_or_context(source, change):
    records = source[0]
    if change == "ids":
        records[5]["job"]["source_case_id"] = "other"
    elif change == "target":
        records[3]["context"]["target"] = 0
    elif change == "reference_missing":
        records[5]["status"] = "unavailable"
    elif change == "grid":
        records[3]["evaluation"]["metric_rows"].pop()
    elif change == "duplicate":
        records.append(deepcopy(records[3]))
    else:
        records[3]["context"]["seed"] = 43
    with pytest.raises(ValueError):
        build(source)


def test_plot_recomputes_paired_mean_from_examples_instead_of_trusting_summary(source):
    key = ("snli--bilstm--b--scratch", 42, "random_101", "delete", 20)
    source[2][key]["mean_difference_comprehensiveness"] += 0.1
    with pytest.raises(ValueError, match="paired plot mean"):
        build(source)
