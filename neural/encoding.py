"""Shared NLI encoding for training and inference, with checkpoint compatibility."""

from neural.tokenizer import tokenize
from neural.vocab import Vocab


def encode_pair(
    premise: str,
    hypothesis: str,
    vocab: Vocab,
    *,
    max_len: int,
    version: str = "balanced_v2",
) -> list[int]:
    """Join premise and hypothesis with SEP under a shared token budget.

    The balanced encoding gives unused space to the longer segment. Legacy
    encoding reproduces truncation used by older checkpoints.

    Args:
        premise: Premise text.
        hypothesis: Hypothesis text.
        vocab: Training vocabulary used to encode both segments.
        max_len: Maximum sequence length, including SEP.
        version: balanced_v2 or legacy_v1 for older checkpoint compatibility.

    Returns:
        Token IDs for the retained premise, SEP and retained hypothesis.

    Raises:
        ValueError: If the length cannot reserve SEP or the encoding version is unknown.
    """
    if max_len < 1:
        raise ValueError("max_len must reserve at least one token for SEP")
    if version not in {"legacy_v1", "balanced_v2"}:
        raise ValueError(f"Unknown pair encoding: {version}")
    prem_ids = vocab.encode(tokenize(premise))
    hyp_ids = vocab.encode(tokenize(hypothesis))
    if len(prem_ids) + 1 + len(hyp_ids) > max_len:
        budget = max_len - 1
        if version == "legacy_v1":
            hyp_budget = min(len(hyp_ids), max(budget, 1) // 2)
            prem_budget = max(budget, 1) - hyp_budget
        else:
            prem_budget = min(len(prem_ids), (budget + 1) // 2)
            hyp_budget = min(len(hyp_ids), budget - prem_budget)
            prem_budget = min(len(prem_ids), budget - hyp_budget)
        prem_ids = prem_ids[:prem_budget]
        hyp_ids = hyp_ids[:hyp_budget]
    return prem_ids + [vocab.sep_id] + hyp_ids
