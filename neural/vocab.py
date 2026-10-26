"""Vocabulary built from training tokens for scratch embeddings."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass
class Vocab:
    """Token-to-id mapping with PAD / UNK / SEP specials."""

    PAD: str = "<pad>"
    UNK: str = "<unk>"
    SEP: str = "<sep>"

    stoi: dict[str, int] | None = None
    itos: list[str] | None = None

    def __post_init__(self) -> None:
        if self.stoi is None or self.itos is None:
            self.itos = [self.PAD, self.UNK, self.SEP]
            self.stoi = {token: index for index, token in enumerate(self.itos)}

    @property
    def pad_id(self) -> int:
        """Return the padding ID from the vocabulary."""
        assert self.stoi is not None
        return self.stoi[self.PAD]

    @property
    def unk_id(self) -> int:
        """Return the unknown-token ID from the vocabulary."""
        assert self.stoi is not None
        return self.stoi[self.UNK]

    @property
    def sep_id(self) -> int:
        """Return the separator ID from the vocabulary."""
        assert self.stoi is not None
        return self.stoi[self.SEP]

    def __len__(self) -> int:
        assert self.itos is not None
        return len(self.itos)

    @classmethod
    def build(cls, token_seqs: Iterable[list[str]], *, min_freq: int = 2) -> Vocab:
        """Build vocabulary from tokenized training sequences.

        Args:
            token_seqs: Iterable of token lists (train only).
            min_freq: Minimum corpus frequency to keep a token.

        Returns:
            Vocab with specials first, then tokens sorted by frequency.
        """
        counts: Counter[str] = Counter()
        for tokens in token_seqs:
            counts.update(tokens)
        specials = [cls.PAD, cls.UNK, cls.SEP]
        kept = [
            token
            for token, freq in counts.most_common()
            if freq >= min_freq and token not in specials
        ]
        itos = specials + kept
        stoi = {token: index for index, token in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    def encode(self, tokens: list[str], *, max_len: int | None = None) -> list[int]:
        """Map tokens to ids, optionally truncating to ``max_len``.

        Args:
            tokens: Token list.
            max_len: If set, truncate to this length.

        Returns:
            List of vocabulary ids (UNK for OOV).
        """
        assert self.stoi is not None
        ids = [self.stoi.get(token, self.unk_id) for token in tokens]
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def state_dict(self) -> dict[str, object]:
        """Serialize vocabulary for checkpoints."""
        assert self.itos is not None
        return {"itos": list(self.itos)}

    @classmethod
    def from_state_dict(cls, state: dict[str, object]) -> Vocab:
        """Restore a vocabulary from checkpoint metadata.

        Args:
            state: Serialized vocabulary containing the ordered itos token list.

        Returns:
            Vocabulary with reconstructed token-to-ID lookup.
        """
        itos = list(state["itos"])  # type: ignore[arg-type]
        stoi = {token: index for index, token in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)
