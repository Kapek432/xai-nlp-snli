"""Class-independent attention rollout for native transformer encoders."""

from __future__ import annotations

from time import perf_counter

import torch
from torch import Tensor

from common.interface import Explanation, TextBatch
from common.perturbations import input_words
from common.words import Aggregation, aggregate_token_scores
from explain.perturbation_context import probabilities, validate_inputs


@torch.no_grad()
def rollout_matrix(attentions: tuple[Tensor, ...], attention_mask: Tensor) -> Tensor:
    """Compose mean-head attention with residual identity and row normalization.

    Args:
        attentions: Nonempty encoder layers in bottom-to-top order, each (B,H,L,L).
        attention_mask: Valid native positions (B,L); padding is excluded at every layer.

    Returns:
        Joint attention (B,L,L), with zero padding rows/columns and unit active row sums.

    Raises:
        ValueError: If attention is missing, malformed, nonfinite, negative or has empty rows.
    """
    if not attentions or attention_mask.ndim != 2:
        raise ValueError("Missing attention layers or malformed attention mask")
    mask = attention_mask.bool()
    batch, width = mask.shape
    identity = torch.diag_embed(mask.to(torch.float64))
    joint = identity.clone()
    valid = mask[:, :, None] & mask[:, None, :]
    for attention in attentions:
        if (
            not isinstance(attention, Tensor)
            or attention.ndim != 4
            or attention.shape[0] != batch
            or attention.shape[1] < 1
            or attention.shape[2:] != (width, width)
            or not bool(torch.isfinite(attention).all())
            or bool((attention < 0).any())
        ):
            raise ValueError("Malformed attention tensor: expected finite nonnegative (B,H,L,L)")
        fused = attention.detach().to(device=mask.device, dtype=torch.float64).mean(1)
        fused = fused.masked_fill(~valid, 0.0)
        if bool((fused.sum(-1)[mask] <= 0).any()):
            raise ValueError("Attention has an empty active row")
        residual = fused + identity
        normalized = residual / residual.sum(-1, keepdim=True).clamp_min(1e-300)
        joint = normalized @ joint
    return joint


@torch.no_grad()
def explain_attention_rollout(
    model: object,
    texts: TextBatch,
    *,
    target: int | None = None,
    aggregation: Aggregation = "sum",
    model_name: str = "model",
    task: str = "sst2",
) -> list[Explanation]:
    """Project CLS attention rollout to visible source words without content renormalization.

    Args:
        model: Native transformer adapter with eager get_attentions and source offsets.
        texts: Sentences or premise/hypothesis pairs, explained independently.
        target: Class used only by downstream metrics; rollout itself is class-independent.
        aggregation: Sum/mean/max subword projection, using the same spans as IG.
        model_name: Stored model identifier.
        task: Stored dataset identifier.

    Returns:
        Nonnegative word scores plus retained content/structural attention mass.
        Structural tokens participate in propagation and are excluded only at projection.
        Scores describe attention mixing, not signed contributions or causal importance.

    Raises:
        TypeError: If the model does not expose native transformer attention.
        ValueError: If settings, source CLS, class or attention are invalid.
    """
    validate_inputs(texts, target)
    if aggregation not in {"sum", "mean", "max"}:
        raise ValueError("Invalid word aggregation")
    if not all(
        callable(getattr(model, name, None))
        for name in ("get_attentions", "encode_for_attribution", "predict_proba")
    ):
        raise TypeError("Rollout requires a native transformer attention adapter")
    cls_id = getattr(getattr(model, "tokenizer", None), "cls_token_id", None)
    if cls_id is None:
        raise ValueError("Rollout requires the native source CLS token")
    results = []
    for item in texts:
        started = perf_counter()
        batch = model.encode_for_attribution([item])
        if (
            batch.input_ids.shape[0] != 1
            or int(batch.input_ids[0, 0]) != cls_id
            or not bool(batch.attention_mask[0, 0])
            or not bool(batch.special_mask[0, 0])
        ):
            raise ValueError("Rollout source position zero must be the active native CLS token")
        original = probabilities(model, [item])[0]
        predicted = int(original.argmax())
        chosen = predicted if target is None else target
        if chosen >= len(original):
            raise ValueError("Target class index is outside the model label schema")
        attentions = model.get_attentions([item])
        joint = rollout_matrix(attentions, batch.attention_mask)
        raw = joint[0, 0]
        token_words = batch.token_words[0]
        attributions = aggregate_token_scores(
            batch.source_words[0] if batch.source_words is not None else input_words(item),
            raw.tolist(),
            offsets=[(w.start, w.end) if w is not None else (0, 0) for w in token_words],
            segments=[w.segment if w is not None else None for w in token_words],
            special_mask=batch.special_mask[0].tolist(),
            aggregation=aggregation,
            projection=batch.word_projection,
            complete_words=batch.complete_words[0] if batch.complete_words is not None else None,
        )
        content = (~batch.special_mask[0]) & batch.attention_mask[0].bool()
        results.append(
            Explanation(
                attributions,
                "attention_rollout",
                model_name,
                task,
                predicted_label=predicted,
                metadata={
                    "class_dependent": False,
                    "target_index": chosen,
                    "score": "attention_mixing_mass",
                    "head_fusion": "mean",
                    "residual": "add_identity_then_row_normalize",
                    "layer_order": "bottom_to_top_left_multiply",
                    "source_token": "CLS",
                    "source_index": 0,
                    "source_token_id": cls_id,
                    "num_layers": len(attentions),
                    "aggregation": aggregation,
                    "word_projection": batch.word_projection,
                    "content_mass": float(raw[content].sum()),
                    "structural_mass": float(raw[~content].sum()),
                    "projected_attribution_sum": sum(a.importance for a in attributions),
                    "content_renormalized": False,
                    "input_coverage": batch.coverage[0],
                    "model_run_id": getattr(model, "run_id", None),
                    "elapsed_seconds": perf_counter() - started,
                },
            )
        )
    return results
