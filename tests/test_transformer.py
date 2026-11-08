"""Local tiny models exercise real WordPiece/BPE offsets and embedding-forward parity."""

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import (
    AutoTokenizer,
    BertConfig,
    BertForSequenceClassification,
    BertTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
    HerbertTokenizer,
)

from common.tasks import get_dataset
from explain.ig import explain_ig
from neural.transformer import TransformerPredictProba


def tiny_wrapper(dataset="sst2", *, max_len=12):
    spec = get_dataset(dataset)
    torch.manual_seed(19)
    if spec.language == "en":
        tokens = [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "[MASK]",
            "a",
            "good",
            "film",
            "bad",
            "kot",
            "śpi",
            ".",
            ",",
            "!",
            "##film",
        ]
        tokenizer = BertTokenizer(vocab={s: i for i, s in enumerate(tokens)}, do_lower_case=False)
        cfg = DistilBertConfig(
            vocab_size=len(tokenizer),
            dim=8,
            hidden_dim=16,
            n_layers=1,
            n_heads=2,
            max_position_embeddings=32,
            num_labels=len(spec.labels),
            dropout=0.0,
            attention_dropout=0.0,
            seq_classif_dropout=0.0,
        )
        cfg.id2label = spec.label_names
        cfg.label2id = {v: k for k, v in spec.label_names.items()}
        cfg._attn_implementation = "eager"
        model = DistilBertForSequenceClassification(cfg)
    else:
        tokens = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"] + list(
            "abcdefghijklmnopqrstuvwxyzĄĘŻÓŁĆąężółć😀İ.,!"
        )
        tokens += [s + "</w>" for s in list("abcdefghijklmnopqrstuvwxyzĄĘŻÓŁĆąężółć😀İ.,!")]
        tokenizer = HerbertTokenizer(vocab={s: i for i, s in enumerate(tokens)}, merges=[])
        cfg = BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=32,
            pad_token_id=tokenizer.pad_token_id,
            num_labels=len(spec.labels),
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        cfg.id2label = spec.label_names
        cfg.label2id = {v: k for k, v in spec.label_names.items()}
        cfg._attn_implementation = "eager"
        model = BertForSequenceClassification(cfg)
    return TransformerPredictProba(
        model, tokenizer, dataset, max_len, torch.device("cpu"), batch_size=2
    )


@pytest.mark.parametrize("dataset", ["sst2", "snli", "polemo2", "cdsc_e"])
def test_tensor_forward_matches_native_ids_and_preserves_gradients(dataset):
    wrapper = tiny_wrapper(dataset)
    texts = (
        ["a good film", "bad"]
        if dataset in {"sst2", "polemo2"}
        else [("kot śpi.", "kot."), ("", "a")]
    )
    batch = wrapper.encode_for_attribution(texts)
    embedded, baseline = wrapper.attribution_embeddings(batch)
    embedded.requires_grad_()
    logits = wrapper.attribution_logits(embedded, batch)
    np.testing.assert_allclose(
        logits.softmax(-1).detach().numpy(), wrapper.predict_proba(texts), atol=1e-7
    )
    native = wrapper.model(
        input_ids=batch.input_ids, attention_mask=batch.attention_mask, **batch.model_inputs
    ).logits
    torch.testing.assert_close(logits, native)
    gradient = torch.autograd.grad(logits[:, 0].sum(), embedded)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert torch.equal(embedded.detach()[batch.special_mask], baseline[batch.special_mask])
    assert not wrapper.model.training


def test_wordpiece_unknown_content_keeps_source_span_and_specials_remain_fixed():
    wrapper = tiny_wrapper()
    batch = wrapper.encode_for_attribution(["😀 Żółć, Żółć!", ""])
    content = [w for w in batch.token_words[0] if w is not None]
    assert [w.text for w in content] == ["😀", "Żółć", ",", "Żółć", "!"]
    assert content[1].start == 2 and content[3].start == 8
    assert all(w is None for w in batch.token_words[1])
    assert wrapper.predict_proba([]).shape == (0, 2)


def test_pair_offsets_are_segment_local_and_truncation_is_reported():
    wrapper = tiny_wrapper("snli", max_len=7)
    batch = wrapper.encode_for_attribution([("a good film a good film", "a good film a good film")])
    words = [w for w in batch.token_words[0] if w is not None]
    assert {w.segment for w in words} == {"premise", "hypothesis"}
    assert {w.segment for w in words if w.start == 0} == {"premise", "hypothesis"}
    assert batch.coverage[0]["truncated"] is True
    assert batch.coverage[0]["retained_tokens"] == 7
    assert (
        wrapper.input_coverage([("a good film a good film", "a good film a good film")])
        == batch.coverage
    )


@pytest.mark.parametrize("dataset", ["sst2", "polemo2"])
def test_attention_and_batched_predictions_are_real_and_consistent(dataset):
    wrapper = tiny_wrapper(dataset)
    texts = ["good film", "bad", "a"]
    probabilities = wrapper.predict_proba(texts)
    np.testing.assert_allclose(
        probabilities, np.concatenate([wrapper.predict_proba([t]) for t in texts]), atol=1e-7
    )
    attentions = wrapper.get_attentions(texts[:1])
    assert len(attentions) == 1 and attentions[0].ndim == 4
    assert torch.isfinite(attentions[0]).all()
    torch.testing.assert_close(attentions[0].sum(-1), torch.ones_like(attentions[0].sum(-1)))


def test_wrapper_checkpoint_round_trip_and_no_overwrite(tmp_path):
    wrapper = tiny_wrapper("cdsc_e")
    texts = [("kot.", "kot."), ("a", "")]
    expected = wrapper.predict_proba(texts)
    path = tmp_path / "checkpoint"
    wrapper.save(path)
    restored = TransformerPredictProba.load(path)
    assert restored.dataset_id == "cdsc_e" and restored.max_len == wrapper.max_len
    assert restored.label_names == wrapper.label_names
    np.testing.assert_allclose(restored.predict_proba(texts), expected, atol=1e-7)
    with pytest.raises(FileExistsError):
        wrapper.save(path)


def test_wrong_label_order_and_too_short_input_limit_are_rejected():
    wrapper = tiny_wrapper("snli")
    wrapper.model.config.id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}
    with pytest.raises(ValueError, match="label"):
        TransformerPredictProba(wrapper.model, wrapper.tokenizer, "snli", 12, torch.device("cpu"))
    with pytest.raises(ValueError):
        tiny_wrapper("sst2", max_len=1)


def test_ig_works_through_wordpiece_adapter():
    wrapper = tiny_wrapper()
    own = explain_ig(wrapper, ["good film"], backend="own", n_steps=4)[0]
    captum = explain_ig(wrapper, ["good film"], backend="captum", n_steps=4)[0]
    assert own.words() == ["good", "film"]
    np.testing.assert_allclose(own.importances(), captum.importances(), atol=1e-8)


def test_real_herbert_tokenizer_bpe_offsets_and_unknown_emoji():
    path = Path("models/hf/herbert-tokenizer")
    if not path.exists():
        pytest.skip("Optional cached HerBERT tokenizer not present")
    wrapper = tiny_wrapper("polemo2", max_len=24)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    cfg = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
        pad_token_id=tokenizer.pad_token_id,
        num_labels=4,
        id2label=get_dataset("polemo2").label_names,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    cfg._attn_implementation = "eager"
    wrapper = TransformerPredictProba(
        BertForSequenceClassification(cfg), tokenizer, "polemo2", 24, torch.device("cpu")
    )
    text = "Żółć, Żółć! 😀 İ"
    result = explain_ig(wrapper, [text], backend="own", n_steps=4)[0]
    assert result.words() == ["Żółć", ",", "Żółć", "!", "😀", "İ"]
    assert [(r.start, r.end) for r in result.attributions] == [
        (0, 4),
        (4, 5),
        (6, 10),
        (10, 11),
        (12, 13),
        (14, 15),
    ]


@pytest.mark.parametrize("separator", ["\v", "\f", "\x85", "\x1c"])
def test_normalization_spanning_token_does_not_break_prediction_or_word_scores(separator):
    wrapper = tiny_wrapper()
    vocabulary = {t: i for t, i in wrapper.tokenizer.get_vocab().items() if t != "##film"}
    wrapper.tokenizer = BertTokenizer(vocab=vocabulary, do_lower_case=False)
    text = "good" + separator + "film"
    probabilities = wrapper.predict_proba([text])
    assert np.isfinite(probabilities).all()
    result = explain_ig(wrapper, [text], backend="own", n_steps=4)[0]
    assert result.words() == ["good", "film"]
    assert result.metadata["word_projection"] == "overlap"
    assert abs(sum(result.importances()) - result.metadata["attribution_sum"]) < 1e-6


def test_normalized_combining_accent_stays_in_complete_original_word_span():
    wrapper = tiny_wrapper()
    wrapper.tokenizer = BertTokenizer(vocab=wrapper.tokenizer.get_vocab(), do_lower_case=True)
    text = "good\u0301 film"
    result = explain_ig(wrapper, [text], backend="own", n_steps=4)[0]
    assert result.words() == ["good\u0301", "film"]
    assert (result.attributions[0].start, result.attributions[0].end) == (0, 5)
    assert result.metadata["input_coverage"]["truncated"] is False


def test_actual_subword_truncation_does_not_expand_to_unseen_suffix():
    wrapper = tiny_wrapper(max_len=3)
    result = explain_ig(wrapper, ["goodfilm"], backend="own", n_steps=4)[0]
    assert result.words() == ["good"]
    assert result.attributions[0].end == 4
    assert result.metadata["input_coverage"]["truncated"] is True


@pytest.mark.parametrize("dataset", ["sst2", "polemo2"])
@pytest.mark.parametrize("method", ["ig", "grad_x_input", "lime", "shap", "occlusion", "rollout"])
def test_adjacent_native_special_tokens_split_occurrences_and_survive_perturbations(
    dataset, method
):
    from eval.faithfulness import evaluate_faithfulness
    from explain.attention import explain_attention_rollout
    from explain.grad_x_input import explain_grad_x_input
    from explain.lime_expl import explain_lime
    from explain.occlusion import explain_occlusion
    from explain.shap_expl import explain_shap

    model = tiny_wrapper(dataset, max_len=24)
    if dataset == "sst2":
        model.tokenizer.add_special_tokens({"mask_token": "<mask>"})
        model.model.resize_token_embeddings(len(model.tokenizer))
    original_predict, calls = model.predict_proba, []

    def recorded(texts):
        calls.extend(texts)
        return original_predict(texts)

    model.predict_proba = recorded
    item = "good<mask>film"
    if method == "ig":
        result = explain_ig(model, [item], task=dataset, n_steps=4, backend="own")[0]
    elif method == "grad_x_input":
        result = explain_grad_x_input(model, [item], task=dataset)[0]
    elif method == "lime":
        result = explain_lime(model, [item], task=dataset, num_samples=16)[0]
    elif method == "shap":
        result = explain_shap(model, [item], task=dataset, max_evals=10)[0]
    elif method == "occlusion":
        result = explain_occlusion(model, [item], task=dataset)[0]
    else:
        result = explain_attention_rollout(model, [item], task=dataset)[0]
    assert result.words() == ["good", "film"]
    assert [(a.start, a.end) for a in result.attributions] == [(0, 4), (10, 14)]
    evaluate_faithfulness(model, [item], [result], k_percents=[0, 50, 100])
    assert calls and all("<mask>" in text for text in calls)
