"""Smoke tests for TF-IDF + LR baselines without Hugging Face downloads."""

import pandas as pd

from baselines.tfidf_lr import TfidfLogRegBaseline


def test_sst2_linear_explanation_uses_nonzero_features() -> None:
    train = pd.DataFrame(
        {
            "text": [
                "wonderful great movie",
                "wonderful lovely film",
                "awful terrible movie",
                "awful dull film",
            ],
            "label": [1, 1, 0, 0],
        }
    )
    model = TfidfLogRegBaseline(mode="sst2", max_features=100, ngram_range=(1, 1), min_df=1, seed=0)
    model.fit(train, label_names={0: "negative", 1: "positive"})

    explanation = model.explain_linear("wonderful movie", top_k=5)
    assert explanation.method == "linear_weight_x_tfidf"
    assert explanation.attributions
    assert all(item.word for item in explanation.attributions)
    assert all(item.kind == "feature" for item in explanation.attributions)
    assert all(item.start is None and item.end is None for item in explanation.attributions)


def test_snli_pair_and_hypothesis_modes() -> None:
    train = pd.DataFrame(
        {
            "premise": ["a man plays guitar", "a man plays guitar", "a dog runs", "a dog runs"],
            "hypothesis": [
                "someone makes music",
                "a man is sleeping",
                "an animal moves",
                "a cat sleeps",
            ],
            "label": [0, 2, 0, 2],
        }
    )
    pair = TfidfLogRegBaseline(
        mode="snli_pair", max_features=200, ngram_range=(1, 1), min_df=1, seed=0
    )
    pair.fit(train, label_names={0: "entailment", 1: "neutral", 2: "contradiction"})
    probs = pair.predict_proba([("a man plays guitar", "someone makes music")])
    assert probs.shape[0] == 1
    assert probs.shape[1] >= 2
    assert abs(float(probs.sum()) - 1.0) < 1e-6

    hyp = TfidfLogRegBaseline(
        mode="snli_hypothesis", max_features=200, ngram_range=(1, 1), min_df=1, seed=0
    )
    hyp.fit(train, label_names={0: "entailment", 1: "neutral", 2: "contradiction"})
    explanation = hyp.explain_linear(("ignored premise", "a man is sleeping"), top_k=5)
    assert explanation.task == "snli"
    assert all(item.segment == "hypothesis" for item in explanation.attributions)
