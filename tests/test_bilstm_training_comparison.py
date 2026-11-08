"""Guard against incomplete replicas and unpaired architecture comparisons."""

import pytest

from scripts.compare_bilstm_training import paired_architectures, summarize


def replica(seed, architecture, score):
    """Make a minimal final result with a seed-specific test metric."""
    return {
        "stage": "final",
        "context_id": architecture,
        "run_id": str(seed),
        "experiment": {
            "variant_id": f"snli--bilstm--{architecture}--scratch",
            "training_seed": seed,
            "variant": {"dataset_id": "snli", "architecture": architecture, "embedding": "scratch"},
        },
        "metrics": {"test": {"n": 100, "accuracy": score, "f1_macro": score, "f1_weighted": score}},
    }


@pytest.mark.parametrize("seeds", [[42, 43], [42, 42, 44]])
def test_missing_or_duplicate_seed_rejected(seeds):
    """Never silently average an incomplete or duplicate set of replicas."""
    with pytest.raises(ValueError, match="Incomplete or duplicate"):
        summarize([replica(seed, "a", 0.5) for seed in seeds])


def test_pairing_uses_seed_order_not_file_order():
    """Pair the same seeds even if histories are read in a different order."""
    records = [
        replica(44, "a", 0.4),
        replica(42, "b", 0.7),
        replica(43, "a", 0.6),
        replica(44, "b", 0.8),
        replica(42, "a", 0.5),
        replica(43, "b", 0.9),
    ]
    rows, _ = summarize(records)
    delta = paired_architectures(rows)[0]["b_minus_a"]["f1_macro"]
    assert delta["seeds"] == pytest.approx([0.2, 0.3, 0.4])
    assert delta["mean"] == pytest.approx(0.3)
    assert delta["sample_sd"] == pytest.approx(0.1)


def test_mixed_context_rejected():
    """Do not pool seeds from different data or training configurations."""
    records = [replica(seed, "a", 0.5) for seed in (42, 43, 44)]
    records[-1]["context_id"] = "different-input"
    with pytest.raises(ValueError, match="Mixed contexts"):
        summarize(records)
