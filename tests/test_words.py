"""Unit tests for WordPiece aggregation."""

import pytest

from common.words import aggregate_subwords_to_words


def test_sum_aggregates_wordpiece_pieces() -> None:
    tokens = ["[CLS]", "un", "##believ", "##able", "movie", "[SEP]"]
    importances = [0.0, 0.1, 0.2, 0.3, 0.5, 0.0]

    words = aggregate_subwords_to_words(tokens, importances, aggregation="sum")

    assert [item.word for item in words] == ["unbelievable", "movie"]
    assert [item.importance for item in words] == [0.6, 0.5]


def test_mean_and_max_aggregation() -> None:
    tokens = ["play", "##ing"]
    importances = [0.2, 0.4]

    mean_words = aggregate_subwords_to_words(tokens, importances, aggregation="mean")
    max_words = aggregate_subwords_to_words(tokens, importances, aggregation="max")

    assert mean_words[0].word == "playing"
    assert mean_words[0].importance == pytest.approx(0.3)
    assert max_words[0].importance == pytest.approx(0.4)


def test_keep_special_tokens_when_requested() -> None:
    tokens = ["[CLS]", "good", "[SEP]"]
    importances = [0.9, 0.1, 0.8]

    words = aggregate_subwords_to_words(
        tokens, importances, aggregation="sum", exclude_special=False
    )

    assert [item.word for item in words] == ["[CLS]", "good", "[SEP]"]
    assert [item.importance for item in words] == [0.9, 0.1, 0.8]


def test_segments_propagate_to_words() -> None:
    tokens = ["A", "man", "[SEP]", "sleep", "##ing"]
    importances = [0.1, 0.2, 0.0, 0.3, 0.4]
    segments = ["premise", "premise", None, "hypothesis", "hypothesis"]

    words = aggregate_subwords_to_words(
        tokens, importances, aggregation="sum", segments=segments
    )

    assert [(item.word, item.segment) for item in words] == [
        ("A", "premise"),
        ("man", "premise"),
        ("sleeping", "hypothesis"),
    ]


def test_length_mismatch_raises() -> None:
    try:
        aggregate_subwords_to_words(["a"], [0.1, 0.2])
    except ValueError as exc:
        assert "length mismatch" in str(exc)
    else:
        raise AssertionError("expected ValueError")
