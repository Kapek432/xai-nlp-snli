"""Offset aggregation is independent of tokenizer spellings and vocabulary."""

import pytest

from common.perturbations import input_words
from common.words import aggregate_token_scores
from neural.tokenizer import tokenize


def test_word_definition_preserves_legacy_bilstm_tokenization():
    for text in ["Żółć, Film!", "  foo-bar / test...", "İ ĄĘ", 'a\tb\n"c"', "<unk>"]:
        assert [word.text.lower() for word in input_words(text)] == tokenize(text)


@pytest.mark.parametrize("aggregation, expected", [("sum", 0.7), ("mean", 0.35), ("max", 0.5)])
def test_aggregation_uses_unicode_offsets_not_wordpiece_or_bpe_spelling(aggregation, expected):
    words = input_words(" Żółć, film")
    result = aggregate_token_scores(
        words,
        [99, 0.2, 0.5, -0.1, 0.3, 99],
        offsets=[(0, 0), (1, 3), (3, 5), (5, 6), (7, 11), (0, 0)],
        segments=[None, "text", "text", "text", "text", None],
        special_mask=[True, False, False, False, False, True],
        aggregation=aggregation,
    )
    assert [r.word for r in result] == ["Żółć", ",", "film"]
    assert result[0].importance == pytest.approx(expected)
    assert (result[0].start, result[0].end) == (1, 5)


def test_same_offsets_in_pair_are_distinct_and_oov_content_is_kept():
    words = input_words(("nieznane", "nieznane"))
    result = aggregate_token_scores(
        words,
        [0.2, 0.4],
        offsets=[(0, 8), (0, 8)],
        segments=["premise", "hypothesis"],
        special_mask=[False, False],
    )
    assert [r.segment for r in result] == ["premise", "hypothesis"]
    assert [r.importance for r in result] == [0.2, 0.4]


def test_partial_word_is_clipped_to_seen_subwords():
    words = input_words("unbelievable unseen")
    result = aggregate_token_scores(
        words,
        [0.3],
        offsets=[(0, 5)],
        segments=["text"],
        special_mask=[False],
    )
    assert [(r.word, r.start, r.end) for r in result] == [("unbel", 0, 5)]


@pytest.mark.parametrize("offset", [(0, 7), (-1, 1), (2, 2), (20, 21)])
def test_ambiguous_or_unmapped_offsets_are_rejected(offset):
    with pytest.raises(ValueError):
        aggregate_token_scores(
            input_words("one two"),
            [0.3],
            offsets=[offset],
            segments=["text"],
            special_mask=[False],
        )


def test_length_mismatches_and_unknown_aggregation_are_rejected():
    with pytest.raises(ValueError):
        aggregate_token_scores(
            input_words("one"),
            [1],
            offsets=[],
            segments=["text"],
            special_mask=[False],
        )
    with pytest.raises(ValueError):
        aggregate_token_scores(
            [],
            [],
            offsets=[],
            segments=[],
            special_mask=[],
            aggregation="unknown",
        )
