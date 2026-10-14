"""Tests for baseline explanation example resolution."""

import pandas as pd

from baselines.examples import resolve_snli_examples, resolve_sst2_examples


def test_resolve_sst2_merges_curated_and_sample() -> None:
    config = {
        "seed": 0,
        "baselines": {
            "examples": {
                "sst2": {
                    "curated": ["hello world"],
                    "from_test": {"n": 2, "seed": 0, "split": "test"},
                }
            }
        },
    }
    splits = {"test": pd.DataFrame({"text": ["a", "b", "c", "d"], "label": [0, 1, 0, 1]})}
    examples = resolve_sst2_examples(config, splits)
    assert examples[0]["source"] == "curated"
    assert examples[0]["text"] == "hello world"
    assert len(examples) == 3
    assert all("text" in item for item in examples)


def test_resolve_snli_from_test_only() -> None:
    config = {
        "seed": 1,
        "baselines": {
            "examples": {
                "snli": {
                    "curated": [],
                    "from_test": {"n": 2, "seed": 1, "split": "test_explain"},
                }
            }
        },
    }
    splits = {
        "test_explain": pd.DataFrame(
            {
                "premise": ["p1", "p2", "p3"],
                "hypothesis": ["h1", "h2", "h3"],
                "label": [0, 1, 2],
            }
        )
    }
    examples = resolve_snli_examples(config, splits)
    assert len(examples) == 2
    assert examples[0]["source"] == "test_sample"
