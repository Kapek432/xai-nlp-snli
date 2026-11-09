import numpy as np
import pytest

from common.interface import Explanation, TokenAttribution
from eval.artifacts import evaluate_premise_swaps, hypothesis_mass, hypothesis_word_agreement


def test_hypothesis_mass_uses_absolute_segmented_token_scores():
    explanation = Explanation(
        [
            TokenAttribution("P", -3, "premise"),
            TokenAttribution("H", -2, "hypothesis"),
            TokenAttribution("H", 1, "hypothesis"),
            TokenAttribution("feature", 99, "hypothesis", kind="feature"),
            TokenAttribution("[SEP]", 99),
        ],
        "ig",
        "model",
        "snli",
    )
    assert hypothesis_mass(explanation) == 0.5
    explanation.attributions = [TokenAttribution("H", 0, "hypothesis")]
    assert hypothesis_mass(explanation) is None


def test_premise_sensitivity_keeps_original_class_and_pairs_swaps_across_batches():
    class Model:
        def __init__(self):
            self.swaps = {"h1": [], "h2": []}

        def predict_proba(self, texts):
            values = []
            for premise, hypothesis in texts:
                if (premise, hypothesis) == ("Original 1", "h1"):
                    values.append([0.9, 0.1])
                elif (premise, hypothesis) == ("Original 2", "h2"):
                    values.append([0.4, 0.6])
                else:
                    self.swaps[hypothesis].append(premise)
                    values.append([0.2, 0.8])
            return np.array(values)

    premises = ["Original 1", "Original 2"]
    pool = [" original   1 ", "Original 2", "a", " A ", "b", "c"]
    first, second = Model(), Model()
    for model, batch_size in [(first, 1), (second, 4)]:
        result = evaluate_premise_swaps(
            model,
            premises,
            ["h1", "h2"],
            replacement_pool=pool,
            n_random_premises=3,
            batch_size=batch_size,
        )
        assert [row.original_class for row in result] == [0, 1]
        assert [row.delta_prem for row in result] == pytest.approx([0.7, -0.2])
    assert first.swaps == second.swaps
    for original, swaps in zip(premises, first.swaps.values()):
        normalized = {" ".join(text.split()).casefold() for text in swaps}
        assert len(normalized) == 3
        assert original.casefold() not in normalized


def test_word_agreement_uses_full_hypothesis_unigrams_and_collapses_repeats():
    text = "Pies biegnie pies obok domu"
    tokens = [
        TokenAttribution("Pies", -9, "hypothesis", start=0, end=4),
        TokenAttribution("biegnie", 4, "hypothesis", start=5, end=12),
        TokenAttribution("pies", 1, "hypothesis", start=13, end=17),
        TokenAttribution("obok", 3, "hypothesis", start=18, end=22),
        TokenAttribution("domu", 2, "hypothesis", start=23, end=27),
        TokenAttribution("dom", 99, "hypothesis", start=23, end=26),
        TokenAttribution("domu", 99, "premise", start=23, end=27),
    ]
    weights = {"pies": -4, "biegnie": 3, "obok": 1, "domu": 2, "dom": 100}
    result = hypothesis_word_agreement(text, tokens, weights)
    assert result["shared_words"] == 4
    assert result["overlap"] == pytest.approx(2 / 3)
    assert result["spearman"] == pytest.approx(0.8)
    assert hypothesis_word_agreement(text, tokens, dict.fromkeys(weights, 1))["overlap"] is None
