"""Streaming vocabulary-only initialization from local GloVe/fastText text vectors."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from neural.vocab import Vocab


def initialize_pretrained(
    weights: Tensor, vocab: Vocab, config: dict[str, Any], *, language: str
) -> dict[str, Any]:
    """Copy dictionary vectors into existing scratch weights and return provenance.

    Only ordinary training-vocabulary rows are replaced. Missing rows, UNK and
    SEP retain the seeded scratch initialization; PAD is zero. fastText .vec
    files provide dictionary lookup only, without subword generation. The whole
    file is checked and hashed, while only matching vocabulary vectors are kept.
    Configuration requires kind, path, source, version, language and sha256;
    trainable defaults to True. Dimensions must match the model explicitly.
    """
    required = {"kind", "path", "source", "version", "language", "sha256"}
    if not required <= config.keys() or config.keys() - required - {"trainable"}:
        raise ValueError("Invalid pretrained embedding configuration keys")
    kind = config["kind"]
    if kind not in {"glove", "fasttext"} or (kind == "glove" and language != "en"):
        raise ValueError("GloVe supports EN; fastText supports EN/PL")
    if language not in {"en", "pl"} or config["language"] != language:
        raise ValueError("Embedding language must match the dataset")
    if any(not isinstance(config[key], str) or not config[key].strip() for key in required):
        raise ValueError("Embedding provenance fields must be nonempty strings")
    if not isinstance(config.get("trainable", True), bool):
        raise ValueError("trainable must be boolean")
    expected = config["sha256"]
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Expected a lowercase SHA-256 digest")
    if weights.ndim != 2 or weights.shape[0] != len(vocab):
        raise ValueError("Embedding matrix must match the vocabulary")
    assert vocab.itos is not None
    special = {vocab.pad_id, vocab.unk_id, vocab.sep_id}
    wanted = {word: i for i, word in enumerate(vocab.itos) if i not in special}
    found: dict[str, Tensor] = {}
    digest = hashlib.sha256()
    count = 0
    declared_count = None
    with Path(config["path"]).open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            digest.update(raw)
            fields = raw.decode("utf-8").split()
            if kind == "fasttext" and line_number == 1:
                if len(fields) != 2:
                    raise ValueError("fastText .vec requires a count/dimension header")
                declared_count, dimension = map(int, fields)
                if declared_count < 1 or dimension != weights.shape[1]:
                    raise ValueError("Invalid fastText count or embedding dimension")
                continue
            if len(fields) != weights.shape[1] + 1:
                raise ValueError(f"Invalid vector dimension at line {line_number}")
            vector = np.asarray(fields[1:], dtype=np.float32)
            if not bool(np.isfinite(vector).all()):
                raise ValueError(f"Nonfinite vector at line {line_number}")
            word = fields[0]
            if word in wanted:
                if word in found:
                    raise ValueError(f"Duplicate vocabulary vector: {word}")
                found[word] = torch.tensor(vector, dtype=weights.dtype)
            count += 1
    if count == 0 or (declared_count is not None and count != declared_count):
        raise ValueError("Empty or truncated embedding file")
    if digest.hexdigest() != expected:
        raise ValueError("Embedding SHA-256 mismatch")
    # Commit only after complete validation, preserving the model on failure.
    with torch.no_grad():
        for word, vector in found.items():
            weights[wanted[word]].copy_(vector.to(weights.device))
        weights[vocab.pad_id].zero_()
    total = len(wanted)
    return {
        **{key: config[key] for key in ("kind", "source", "version", "language", "sha256")},
        "format": "text_dictionary",
        "subword": False,
        "dimension": weights.shape[1],
        "source_vectors": count,
        "vocabulary_types": total,
        "matched_types": len(found),
        "oov_types": total - len(found),
        "type_coverage": len(found) / total if total else None,
        "coverage_scope": "training_vocabulary_excluding_PAD_UNK_SEP",
        "unmatched_initialization": "seeded_scratch",
        "pad": "zero",
        "unk_sep": "seeded_scratch",
        "trainable": config.get("trainable", True),
    }
