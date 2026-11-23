import numpy as np
import pandas as pd
import pytest

from scripts.analyze_h4_lengths import match_lengths, rho, summarize


def test_length_confounding_removed_and_degenerate_residual_undefined():
    rng = np.random.default_rng(7)
    length = np.arange(200)
    frame = pd.DataFrame(
        dict(
            n_h=length,
            n_p=rng.permutation(length),
            label=length % 3,
            hypothesis_mass=length,
            delta_prem=length + rng.normal(0, 10, 200),
        )
    )
    assert rho(frame, "hypothesis_mass") > 0.95
    assert rho(frame, "hypothesis_mass", True) is None
    frame.hypothesis_mass = rng.normal(size=200) + length / 10
    assert abs(rho(frame, "hypothesis_mass", True)) < 0.15
    frame.hypothesis_mass = 1
    assert rho(frame, "hypothesis_mass") is None


def test_matching_visible_words_and_identity():
    rows = pd.DataFrame([dict(example_id="a", label=2, xai_target=1, hypothesis_mass=0.6)])
    examples = {
        "a": dict(
            label=2,
            target_index=1,
            attributions=[
                dict(kind="token", segment="hypothesis"),
                dict(kind="token", segment="premise"),
                dict(kind="special", segment="hypothesis"),
            ],
        )
    }
    matched = match_lengths(rows, examples)
    assert matched.expected_mass.iloc[0] == 0.5
    assert matched.excess_mass.iloc[0] == pytest.approx(0.1)
    examples["a"]["target_index"] = 0
    with pytest.raises(ValueError, match="identity"):
        match_lengths(rows, examples)
    with pytest.raises(ValueError, match="Duplicate"):
        match_lengths(pd.concat([rows, rows]), examples)


def test_affine_rank_invariance_and_bootstrap_null():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        rng.normal(size=(60, 4)), columns=["hypothesis_mass", "delta_prem", "n_h", "n_p"]
    )
    frame["label"] = np.arange(60) % 3
    original = rho(frame, "hypothesis_mass", True)
    assert rho(frame.sample(frac=1, random_state=2), "hypothesis_mass", True) == pytest.approx(
        original
    )
    frame.hypothesis_mass = 4 * frame.hypothesis_mass + 10
    assert rho(frame, "hypothesis_mass", True) == pytest.approx(original)
    frame["expected_mass"] = 0.5
    frame["excess_mass"] = 0.0
    summary = summarize(frame, 20, 42)
    assert summary["excess_spearman"]["estimate"] is None
    assert summary["excess_spearman"]["valid_resamples"] == 0
