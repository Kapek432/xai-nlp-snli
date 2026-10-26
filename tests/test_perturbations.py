"""Occurrence-level perturbations keep Unicode spans and NLI segments distinct."""

import pytest

from common.perturbations import input_words, perturb_input, top_k_indices


def test_words_use_original_unicode_offsets_and_keep_repeated_occurrences():
    text = "  Żółć, Żółć! 😀 İ "
    words = input_words(text)
    assert [w.text for w in words] == ["Żółć", ",", "Żółć", "!", "😀", "İ"]
    assert [text[w.start : w.end] for w in words] == [w.text for w in words]
    assert words[0].start == 2 and words[2].start == 8
    assert all(w.segment == "text" for w in words)


def test_delete_changes_only_selected_occurrence_and_preserves_whitespace():
    assert perturb_input("kot  kot!", [1]) == "kot  !"
    assert perturb_input("kot  kot!", []) == "kot  kot!"


def test_pair_selection_does_not_cross_segment_boundaries():
    pair = ("Kot śpi.", "Kot śpi.")
    words = input_words(pair)
    assert [w.segment for w in words] == ["premise"] * 3 + ["hypothesis"] * 3
    assert perturb_input(pair, [3], removal="mask", mask_token="[MASK]") == (
        "Kot śpi.",
        "[MASK] śpi.",
    )
    assert perturb_input(pair, [1, 4], keep_only=True) == (" śpi", " śpi")


def test_mask_must_be_explicit_and_valid():
    for mask in [None, "", "  "]:
        with pytest.raises(ValueError, match="mask"):
            perturb_input("tekst", [0], removal="mask", mask_token=mask)


def test_visible_spans_exclude_truncated_suffix_even_after_deletion():
    text = "dobry film ukryty dalszy tekst"
    visible = input_words(text)[:2]
    assert perturb_input(text, [], words=visible) == "dobry film"
    assert perturb_input(text, [0], words=visible) == " film"
    assert perturb_input(text, [1], keep_only=True, words=visible) == " film"
    assert perturb_input(("kot ukryty", "pies ukryty"), [], words=[]) == ("", "")


def test_empty_inputs_and_empty_segments_are_valid():
    assert input_words("") == []
    assert perturb_input("", []) == ""
    assert perturb_input(("", "kot"), [0]) == ("", "")


@pytest.mark.parametrize("selected", [[-1], [2], [0, 0], [0.5], [True]])
def test_invalid_occurrence_indices_are_rejected(selected):
    with pytest.raises(ValueError):
        perturb_input("dwa słowa", selected)


def test_top_k_has_explicit_signed_and_absolute_rankings_and_stable_ties():
    assert top_k_indices([0.2, -0.8, 0.2], 1) == [0]
    assert top_k_indices([0.2, -0.8, 0.2], 50) == [0, 2]
    assert top_k_indices([0.2, -0.8, 0.2], 50, ranking="absolute") == [1, 0]
    assert top_k_indices([], 20) == []
    assert top_k_indices([1], 0) == []
    assert top_k_indices([1, 2], 100) == [1, 0]


@pytest.mark.parametrize("percent", [-1, 101, float("nan"), float("inf")])
def test_invalid_percentages_are_rejected(percent):
    with pytest.raises(ValueError):
        top_k_indices([1], percent)


def test_nonfinite_importances_and_unknown_options_are_rejected():
    with pytest.raises(ValueError):
        top_k_indices([float("nan")], 5)
    with pytest.raises(ValueError):
        top_k_indices([1], 5, ranking="unknown")
    with pytest.raises(ValueError):
        perturb_input("tekst", [0], removal="unknown")
