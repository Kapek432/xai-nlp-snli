"""Shared NLI encoding for training and inference, with checkpoint compatibility."""

from neural.tokenizer import tokenize
from neural.vocab import Vocab


def pair_token_limits(
    premise_count: int,
    hypothesis_count: int,
    *,
    max_len: int,
    version: str = "balanced_v2",
) -> tuple[int, int]:
    """Return retained segment lengths using the checkpoint's original allocation.

    Args:
        premise_count: Number of original premise tokens.
        hypothesis_count: Number of original hypothesis tokens.
        max_len: Token budget including SEP.
        version: balanced_v2 or exact legacy_v1 allocation.

    Returns:
        Retained premise and hypothesis counts. Legacy behavior is reproduced exactly.

    Raises:
        ValueError: If counts, budget or encoding version are invalid.
    """
    if min(premise_count, hypothesis_count) < 0 or max_len < 1:
        raise ValueError("Counts must be nonnegative and max_len must reserve SEP")
    if version not in {"legacy_v1", "balanced_v2"}:
        raise ValueError(f"Unknown pair encoding: {version}")
    if premise_count + hypothesis_count + 1 <= max_len:
        return premise_count, hypothesis_count
    budget = max_len - 1
    if version == "legacy_v1":
        hypothesis_budget = min(hypothesis_count, max(budget, 1) // 2)
        premise_budget = max(budget, 1) - hypothesis_budget
    else:
        premise_budget = min(premise_count, (budget + 1) // 2)
        hypothesis_budget = min(hypothesis_count, budget - premise_budget)
        premise_budget = min(premise_count, budget - hypothesis_budget)
    return min(premise_count, premise_budget), min(hypothesis_count, hypothesis_budget)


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
    prem_ids = vocab.encode(tokenize(premise))
    hyp_ids = vocab.encode(tokenize(hypothesis))
    prem_count, hyp_count = pair_token_limits(
        len(prem_ids), len(hyp_ids), max_len=max_len, version=version
    )
    return prem_ids[:prem_count] + [vocab.sep_id] + hyp_ids[:hyp_count]
