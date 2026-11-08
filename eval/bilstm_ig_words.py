"""Project audited BiLSTM IG onto source occurrences and evaluate conditional faithfulness."""

from __future__ import annotations

import math
from dataclasses import asdict
from time import perf_counter

import torch

from common.interface import Explanation
from common.perturbations import input_words
from common.words import aggregate_token_scores
from eval.faithfulness import evaluate_faithfulness
from neural.bilstm_ig_validation import digest


def project_accepted_ig(model, item, outcome, *, context, case_id, protocol_id):
    """Bind accepted raw-token scores to exact original visible occurrences.

    The caller must verify checkpoint bytes before loading the model and audit the
    source numerical outcome. Structural positions have a fixed PAD-path baseline
    and must carry zero mass; they cannot silently lose a nonzero attribution.
    """
    if outcome.case_id != case_id or outcome.protocol_id != protocol_id:
        raise ValueError("Outcome identity differs")
    if outcome.status != "accepted":
        return None
    if (
        digest(list(item) if isinstance(item, tuple) else item) != context["input_digest"]
        or model.run_id != context["run_id"]
        or model.dataset_id != context["dataset"]
        or model.model.architecture != "b"
        or next(model.model.parameters()).dtype != torch.float32
        or context["baseline"] != "pad"
        or context["score"] != "logit"
        or context["score_layout"] != "encoded_token_positions"
    ):
        raise ValueError("Input, model or raw-score context differs")
    batch = model.encode_for_attribution([item])
    scores = list(outcome.scores)
    token_words = batch.token_words[0]
    special = batch.special_mask[0].tolist()
    if len(scores) != len(token_words) or len(scores) != context["retained_token_count"]:
        raise ValueError("Encoded attribution shape differs")
    special_max = max((abs(v) for v, flag in zip(scores, special, strict=True) if flag), default=0)
    if special_max > 1e-12:
        raise ValueError("Nonzero structural attribution cannot be dropped")
    with torch.no_grad():
        actual, _ = model.attribution_embeddings(batch)
        logits = model.attribution_logits(actual, batch)[0]
        predicted = int(logits.argmax())
    if predicted != context["target"]:
        raise ValueError("Original predicted target differs")
    words = aggregate_token_scores(
        input_words(item),
        scores,
        offsets=[(w.start, w.end) if w is not None else (0, 0) for w in token_words],
        segments=[w.segment if w is not None else None for w in token_words],
        special_mask=special,
        aggregation="sum",
        projection="strict",
    )
    raw_sum, word_sum = sum(scores), sum(w.importance for w in words)
    if not math.isclose(raw_sum, word_sum, rel_tol=0, abs_tol=1e-10):
        raise ValueError("Projection did not preserve raw attribution mass")
    return Explanation(
        words,
        "ig",
        context["variant"],
        context["dataset"],
        predicted_label=predicted,
        metadata={
            "model_run_id": model.run_id,
            "target_index": predicted,
            "diagnostic_case_id": case_id,
            "diagnostic_protocol_id": protocol_id,
            "numerical_status": outcome.status,
            "baseline": "pad",
            "score": "logit",
            "integration_method": "gausslegendre_refinement",
            "aggregation": "sum",
            "ig_dtype": "float64",
            "metric_prediction_dtype": "float32",
            "checkpoint_fingerprint": context["checkpoint"],
            "input_digest": context["input_digest"],
            "raw_attribution_sum": raw_sum,
            "word_attribution_sum": word_sum,
            "structural_max_abs": special_max,
            "input_coverage": batch.coverage[0],
            "encoded_token_count": len(scores),
            "visible_word_count": len(words),
        },
    )


def evaluate_accepted_ig(model, item, outcome, *, context, case_id, protocol_id, settings):
    """Evaluate accepted cases only; unavailable cases never touch a model or metric.

    Attribution ranking explains logits; comp/suff measure signed probability
    drops of the same fixed original class on the original FP32 checkpoint.
    Endpoint controls are kept separate from the protocol's five reporting k's.
    """
    started = perf_counter()
    explanation = project_accepted_ig(
        model, item, outcome, context=context, case_id=case_id, protocol_id=protocol_id
    )
    if explanation is None:
        return {"explanation": None, "metric_rows": None, "endpoint_controls": None}
    rows, controls = [], []
    for removal in settings["removals"]:
        computed = evaluate_faithfulness(
            model,
            [item],
            [explanation],
            k_percents=[0, *settings["k_percents"], 100],
            removal=removal,
            mask_token=settings["mask_token"] if removal == "mask" else None,
            ranking=settings["ranking"],
            batch_size=settings["batch_size"],
        )
        zero, full = computed[0], computed[-1]
        if zero["comprehensiveness"] != 0 or full["sufficiency"] != 0:
            raise ValueError("Faithfulness no-op endpoint failed")
        if not math.isclose(
            zero["sufficiency"], full["comprehensiveness"], rel_tol=0, abs_tol=1e-7
        ):
            raise ValueError("Empty-visible-content endpoints disagree")
        rows.extend(computed[1:-1])
        controls.append(
            {
                "removal": removal,
                "comp_at_zero": zero["comprehensiveness"],
                "suff_at_hundred": full["sufficiency"],
                "empty_content_drop": zero["sufficiency"],
            }
        )
    return {
        "explanation": asdict(explanation),
        "metric_rows": rows,
        "endpoint_controls": controls,
        "evaluation_seconds": perf_counter() - started,
    }
