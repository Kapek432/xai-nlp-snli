"""BiLSTM classifier and ``predict_proba`` wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from torch import Tensor

from common.interface import TextBatch
from neural.tokenizer import tokenize
from neural.vocab import Vocab

TaskMode = Literal["sst2", "snli"]


class BiLSTMClassifier(nn.Module):
    """Embedding → BiLSTM → masked mean pool → linear classifier."""

    def __init__(
        self,
        *,
        vocab_size: int,
        embed_dim: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        n_classes: int,
        pad_id: int,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, n_classes)

    def forward(self, input_ids: Tensor, lengths: Tensor) -> Tensor:
        """Return class logits for a padded batch.

        Args:
            input_ids: Long tensor ``(batch, seq)``.
            lengths: True lengths ``(batch,)`` before padding.

        Returns:
            Logits ``(batch, n_classes)``.
        """
        embedded = self.embedding(input_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        mask = (input_ids != self.pad_id).unsqueeze(-1).to(outputs.dtype)
        summed = (outputs * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / denom
        return self.classifier(self.dropout(pooled))


@dataclass
class BiLSTMPredictProba:
    """Task wrapper exposing the shared ``predict_proba`` interface."""

    model: BiLSTMClassifier
    vocab: Vocab
    mode: TaskMode
    label_names: dict[int, str]
    max_len: int
    device: torch.device

    def predict_proba(self, texts: TextBatch) -> NDArray[np.floating]:
        """Return class probabilities with shape ``(batch, n_classes)``."""
        self.model.eval()
        input_ids, lengths = self._encode_batch(texts)
        input_ids = input_ids.to(self.device)
        lengths = lengths.to(self.device)
        with torch.no_grad():
            logits = self.model(input_ids, lengths)
            probs = torch.softmax(logits, dim=-1)
        return probs.cpu().numpy()

    def predict(self, texts: TextBatch) -> NDArray[np.int_]:
        """Return predicted class indices."""
        probs = self.predict_proba(texts)
        return probs.argmax(axis=1).astype(np.int_)

    def _encode_batch(self, texts: TextBatch) -> tuple[Tensor, Tensor]:
        sequences: list[list[int]] = []
        if self.mode == "sst2":
            for text in texts:  # type: ignore[assignment]
                tokens = tokenize(str(text))
                sequences.append(self.vocab.encode(tokens, max_len=self.max_len))
        else:
            for item in texts:
                premise, hypothesis = item  # type: ignore[misc]
                prem_tokens = tokenize(str(premise))
                hyp_tokens = tokenize(str(hypothesis))
                # Reserve room for SEP when truncating the joined sequence.
                budget = max(self.max_len - 1, 1)
                prem_ids = self.vocab.encode(prem_tokens)
                hyp_ids = self.vocab.encode(hyp_tokens)
                # Prefer keeping hypothesis when truncating (artefact diagnostics).
                if len(prem_ids) + 1 + len(hyp_ids) > self.max_len:
                    hyp_budget = min(len(hyp_ids), budget // 2)
                    prem_budget = budget - hyp_budget
                    prem_ids = prem_ids[:prem_budget]
                    hyp_ids = hyp_ids[:hyp_budget]
                sequences.append(prem_ids + [self.vocab.sep_id] + hyp_ids)

        lengths = torch.tensor([max(len(seq), 1) for seq in sequences], dtype=torch.long)
        max_len = int(lengths.max().item())
        batch = torch.full((len(sequences), max_len), self.vocab.pad_id, dtype=torch.long)
        for row, seq in enumerate(sequences):
            if not seq:
                batch[row, 0] = self.vocab.unk_id
                lengths[row] = 1
            else:
                batch[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return batch, lengths

    def save(self, path: Path | str) -> None:
        """Save model weights, vocab, and metadata to ``path``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "mode": self.mode,
            "max_len": self.max_len,
            "label_names": self.label_names,
            "vocab": self.vocab.state_dict(),
            "model_state": self.model.state_dict(),
            "model_config": {
                "vocab_size": self.model.embedding.num_embeddings,
                "embed_dim": self.model.embedding.embedding_dim,
                "hidden_size": self.model.lstm.hidden_size,
                "num_layers": self.model.lstm.num_layers,
                "dropout": self.model.dropout.p,
                "n_classes": self.model.classifier.out_features,
                "pad_id": self.model.pad_id,
            },
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path | str, *, device: torch.device | None = None) -> BiLSTMPredictProba:
        """Load a saved wrapper from disk."""
        device = device or torch.device("cpu")
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        vocab = Vocab.from_state_dict(payload["vocab"])
        cfg = payload["model_config"]
        model = BiLSTMClassifier(**cfg)
        model.load_state_dict(payload["model_state"])
        model.to(device)
        model.eval()
        return cls(
            model=model,
            vocab=vocab,
            mode=payload["mode"],
            label_names={int(k): v for k, v in payload["label_names"].items()},
            max_len=int(payload["max_len"]),
            device=device,
        )
