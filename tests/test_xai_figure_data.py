"""Scientific figures use matched source IDs and keep experimental seeds separate."""

from dataclasses import replace

import pytest

from eval.published_jobs import load_published_job
from tests.test_explanation_runs import project, run


@pytest.fixture
def figure_jobs(tmp_path):
    root, config, request = project(tmp_path)
    a = run(root, config, request)
    b = run(
        root, config, replace(request, method="occlusion", method_seed=None, cohort_split="slow")
    )
    base = root / "results/experiments"
    return [
        load_published_job(base / a["experiment_id"]),
        load_published_job(base / b["experiment_id"]),
    ]


def test_common_view_restricts_full_scores_before_bootstrap_without_mutating_sources(figure_jobs):
    from eval.xai_figure_data import matched_analysis

    fast, slow = figure_jobs
    before = {key: dict(values) for key, values in fast.scores.items()}
    report = matched_analysis(figure_jobs, expected_n=2, n_resamples=64)
    assert report["common_n"] == 2
    assert report["common_ids"] == sorted(slow.examples)
    assert fast.scores == before
    assert len(report["jobs"]) == 2 and len(report["comparisons"]) == 1
    row = next(j for j in report["jobs"] if j["method"] == "random")
    assert row["source_n"] == 4 and row["excluded_n"] == 2
    for stat in row["statistics"]:
        key = (stat["removal"], stat["k_percent"], stat["metric"])
        expected = sum(before[key][i] for i in report["common_ids"]) / 2
        assert stat["estimate"] == pytest.approx(expected)
        assert stat["n"] == 2 and stat["method_seed"] == 101
    comparison = report["comparisons"][0]
    assert comparison["right_experiment_id"] == fast.definition["experiment_id"]
    assert all(point["paired_n"] == 2 for point in comparison["results"])


def test_different_slow_id_sets_and_diagnostic_sources_are_rejected(figure_jobs):
    from eval.xai_figure_data import common_ids

    fast, slow = figure_jobs
    other_ids = sorted(set(fast.examples) - set(slow.examples))
    shifted = replace(slow, examples={i: fast.examples[i] for i in other_ids})
    with pytest.raises(ValueError, match="slow|Slow|ID"):
        common_ids([fast, slow, shifted], expected_n=2)
    diagnostic = replace(slow, summary={**slow.summary, "scope": "diagnostic"})
    with pytest.raises(ValueError, match="diagnostic|Diagnostic"):
        common_ids([fast, diagnostic], expected_n=2)


def test_stochastic_contrast_requires_matching_random_seed(figure_jobs):
    from eval.xai_figure_data import matched_analysis

    fast, slow = figure_jobs
    stochastic = replace(slow, definition={**slow.definition, "method": "lime", "method_seed": 102})
    with pytest.raises(ValueError, match="random|Random"):
        matched_analysis([fast, stochastic], expected_n=2, n_resamples=64)


def test_source_hash_gate_rejects_modified_statistics_before_loading_jobs(tmp_path):
    import hashlib
    import json

    from eval.xai_figure_data import read_bound_sources

    stats = tmp_path / "stats.json"
    stats.write_text("{}")
    imports = tmp_path / "import.json"
    imports.write_text("{}")
    proof = tmp_path / "verification.json"
    proof.write_text(
        json.dumps(
            {
                "statistics_path": "stats.json",
                "statistics_sha256": hashlib.sha256(stats.read_bytes()).hexdigest(),
                "import_report": "import.json",
                "import_report_sha256": hashlib.sha256(imports.read_bytes()).hexdigest(),
            }
        )
    )
    stats.write_text('{"modified":true}')
    with pytest.raises(ValueError, match="SHA|hash|fingerprint"):
        read_bound_sources(tmp_path, proof)
