"""Data split regression tests without network access."""

import pandas as pd
import pytest

from data_io import sst2


def test_sst2_keeps_duplicate_texts_together_and_preserves_labels(monkeypatch):
    sentences = [f"sentence {i}" for i in range(40)] * 3
    labels = [i % 2 for i in range(40)] * 3
    labels[-1] = 1 - labels[-1]  # Annotation conflict must not split a group.
    dataset = {
        "train": {"sentence": sentences, "label": labels},
        "validation": {"sentence": ["held out", "official test"], "label": [0, 1]},
    }
    monkeypatch.setattr(sst2, "load_dataset", lambda *args: dataset)
    first = sst2.load_sst2_splits(val_fraction_from_train=0.25)
    second = sst2.load_sst2_splits(val_fraction_from_train=0.25)
    assert set(first["train"].text).isdisjoint(first["val"].text)
    assert len(first["train"]) + len(first["val"]) == len(sentences)
    combined = pd.concat([first["train"], first["val"]])
    assert combined.groupby(["text", "label"]).size().to_dict() == (
        pd.DataFrame({"text": sentences, "label": labels})
        .groupby(["text", "label"])
        .size()
        .to_dict()
    )
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_primary_split_overlap_is_rejected():
    from data_io.validation import validate_split_separation

    frame = pd.DataFrame({"text": ["same text"], "label": [0]})
    with pytest.raises(ValueError, match="train.*val"):
        validate_split_separation({"train": frame, "val": frame}, columns=["text"])


def test_explanation_subset_is_allowed_to_overlap_test():
    from data_io.validation import validate_split_separation

    test = pd.DataFrame({"text": ["test"], "label": [0]})
    validate_split_separation({"test": test, "test_explain": test}, columns=["text"])
