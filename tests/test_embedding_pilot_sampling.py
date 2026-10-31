"""Pilot samples stay within their original split and preserve all label groups."""

import pandas as pd

from scripts.pilot_pretrained_bilstm import stratified_sample


def test_sampling_is_balanced_bounded_and_repeatable():
    frame = pd.DataFrame(
        {"label": [0] * 100 + [1] * 40 + [2] * 10, "text": [f"row {i}" for i in range(150)]},
        index=range(300, 450),
    )
    sample = stratified_sample(frame, 30, 42)
    assert sample.label.value_counts().to_dict() == {0: 10, 1: 10, 2: 10}
    assert len(sample) == 30 and sample.index.is_unique
    assert set(sample.index) <= set(frame.index)
    pd.testing.assert_frame_equal(sample, stratified_sample(frame, 30, 42))
    pd.testing.assert_frame_equal(frame.loc[sample.index], sample)


def test_rare_class_is_preserved_without_duplicate_rows():
    frame = pd.DataFrame({"label": [0] * 100 + [1], "text": [f"row {i}" for i in range(101)]})
    sample = stratified_sample(frame, 64, 42)
    assert len(sample) == 33
    assert sample.index.is_unique
    assert set(sample.label) == {0, 1}
