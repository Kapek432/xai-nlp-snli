import pytest

from scripts.analyze_ig_audit_agreement import agreement, paired_summary


def test_agreement_ties_and_signed_ranking():
    assert agreement([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(
        {"jaccard": 1, "spearman": 1}
    )
    assert agreement([-10, 1, 2, 3, 4], [10, 1, 2, 3, 4])["jaccard"] == 0
    assert agreement([1, 1, 1], [1, 2, 3])["spearman"] is None


def test_pairwise_defined_intersection_preserves_ids():
    rows = [
        dict(example_id="a", left=2.0, right=1.0),
        dict(example_id="b", left=None, right=100.0),
        dict(example_id="c", left=3.0, right=2.0),
    ]
    result = paired_summary(rows, "left", "right")
    assert result["n"] == 2
    assert result["excluded_undefined_ids"] == ["b"]
    assert result["left_minus_right"]["estimate"] == 1
