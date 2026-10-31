"""BiLSTM classifier and ``predict_proba`` wrapper."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from torch import Tensor

from common.interface import TextBatch
from common.tasks import DatasetSpec, get_dataset
from neural.attribution import AttributionBatch, bilstm_attribution_batch
from neural.encoding import encode_pair
from neural.tokenizer import tokenize
from neural.vocab import Vocab

TaskMode = Literal["sst2", "snli", "text", "pair"]


def input_mode_for(mode: TaskMode) -> str:
    """Resolve a BiLSTM task mode to text or pair input.

    Args:
        mode: Generic input mode or legacy dataset-specific mode.

    Returns:
        Canonical text or pair mode.

    Raises:
        ValueError: If the mode is unsupported.
    """
    if mode not in {"sst2", "snli", "text", "pair"}:
        raise ValueError(f"Unknown BiLSTM mode: {mode}")
    return {"sst2": "text", "snli": "pair"}.get(mode, mode)


def dataset_for_mode(mode: TaskMode, dataset_id: str | None) -> DatasetSpec:
    """Resolve the dataset schema and verify its input mode.

    Args:
        mode: Generic input mode or legacy EN dataset-specific mode.
        dataset_id: Explicit dataset identifier for generic modes.

    Returns:
        Dataset specification matching the input mode.

    Raises:
        ValueError: If the dataset is unknown, required but missing, or incompatible.
    """
    if dataset_id is None:
        if mode not in {"sst2", "snli"}:
            raise ValueError("Generic BiLSTM modes require dataset_id")
        dataset_id = mode
    spec = get_dataset(dataset_id)
    if (input_mode_for(mode) == "text") != (spec.task_type == "sentiment"):
        raise ValueError(f"Input mode {mode} does not match {spec.task_type}")
    return spec


class BiLSTMClassifier(nn.Module):
    """Shared BiLSTM encoder with joined-input A or separately encoded NLI B."""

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
        embedding_trainable: bool = True,
        architecture: str = "a",
        sep_id: int | None = None,
    ) -> None:
        """Create a bidirectional LSTM classifier with selectable pair encoding.

        Args:
            vocab_size: Number of token IDs in the vocabulary.
            embed_dim: Number of embedding dimensions.
            hidden_size: LSTM hidden units per direction.
            num_layers: Number of stacked recurrent layers.
            dropout: Dropout probability between layers and before classification.
            n_classes: Number of output classes.
            pad_id: Token ID excluded from pooling.
            embedding_trainable: Whether training updates the embedding weights.
            architecture: a joins the input; b encodes each NLI segment separately.
            sep_id: Structural separator required for architecture b.
        """
        super().__init__()
        if architecture not in {"a", "b"}:
            raise ValueError("Unknown BiLSTM architecture")
        if architecture == "b" and (
            type(sep_id) is not int or not 0 <= sep_id < vocab_size or sep_id == pad_id
        ):
            raise ValueError("Bi-encoder requires a distinct SEP ID")
        self.architecture = architecture
        self.sep_id = sep_id
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.embedding.weight.requires_grad_(embedding_trainable)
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
        self.classifier = nn.Linear(hidden_size * (8 if architecture == "b" else 2), n_classes)

    def forward(self, input_ids: Tensor, lengths: Tensor) -> Tensor:
        """Return class logits for a padded batch.

        Args:
            input_ids: Long tensor ``(batch, seq)``.
            lengths: True lengths ``(batch,)`` before padding.

        Returns:
            Logits ``(batch, n_classes)``.
        """
        return self.forward_from_embeddings(
            self.embedding(input_ids),
            lengths,
            input_ids != self.pad_id,
            self.segment_ids(input_ids, lengths) if self.architecture == "b" else None,
        )

    def segment_ids(self, input_ids: Tensor, lengths: Tensor) -> Tensor:
        """Return fixed P/H membership, excluding SEP and padding, from original IDs."""
        separators = input_ids == self.sep_id
        if not bool((separators.sum(dim=1) == 1).all()):
            raise ValueError("Bi-encoder requires exactly one SEP per input")
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
        boundary = separators.long().argmax(dim=1)[:, None]
        if bool((boundary[:, 0] >= lengths).any()):
            raise ValueError("SEP must be inside the original sequence length")
        segments = (positions > boundary).long().expand_as(input_ids).clone()
        segments[separators | (positions >= lengths[:, None])] = -1
        return segments

    def forward_from_embeddings(
        self,
        embedded: Tensor,
        lengths: Tensor,
        pooling_mask: Tensor,
        segment_ids: Tensor | None = None,
    ) -> Tensor:
        """Return logits with the original lengths and pooling mask held fixed.

        Args:
            embedded: Differentiable embeddings, shape (batch, sequence, embedding).
            lengths: Original sequence lengths; never recomputed from a PAD baseline.
            pooling_mask: Original token mask, shape (batch, sequence).
            segment_ids: Fixed original P/H membership for architecture b.

        Returns:
            Class logits retaining the gradient path to embedded.

        Raises:
            ValueError: If tensor shapes or sequence lengths are invalid.
        """
        if embedded.ndim != 3 or embedded.shape[:2] != pooling_mask.shape:
            raise ValueError("Embedding and pooling mask shapes must agree")
        if embedded.shape[2] != self.embedding.embedding_dim:
            raise ValueError("Unexpected embedding dimension")
        if lengths.shape != (embedded.shape[0],):
            raise ValueError("One sequence length is required per input")
        if bool((lengths < 1).any()) or bool((lengths > embedded.shape[1]).any()):
            raise ValueError("Sequence lengths must be within the embedding sequence")
        if self.architecture == "b":
            if segment_ids is None or segment_ids.shape != pooling_mask.shape:
                raise ValueError("Bi-encoder requires original segment membership")
            vectors = []
            for segment in (0, 1):
                sequences = [
                    embedded[row][(segment_ids[row] == segment) & pooling_mask[row]]
                    for row in range(embedded.shape[0])
                ]
                counts = torch.tensor([len(seq) for seq in sequences], device=embedded.device)
                # Empty segments use a dummy zero slot, then an exactly zero representation.
                sequences = [
                    seq if len(seq) else embedded[row, :1] * 0 for row, seq in enumerate(sequences)
                ]
                padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
                mask = (
                    torch.arange(padded.shape[1], device=embedded.device)[None, :] < counts[:, None]
                )
                vectors.append(self._pool_embeddings(padded, counts.clamp(min=1), mask))
            u, v = vectors
            pooled = torch.cat((u, v, (u - v).abs(), u * v), dim=1)
        else:
            pooled = self._pool_embeddings(embedded, lengths, pooling_mask)
        return self.classifier(self.dropout(pooled))

    def _pool_embeddings(self, embedded: Tensor, lengths: Tensor, pooling_mask: Tensor) -> Tensor:
        """Apply the shared recurrent encoder and masked mean pooling."""
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=embedded.shape[1]
        )
        mask = pooling_mask.unsqueeze(-1).to(outputs.dtype)
        summed = (outputs * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = summed / denom
        return pooled


@dataclass
class BiLSTMPredictProba:
    """Task wrapper exposing the shared ``predict_proba`` interface."""

    model: BiLSTMClassifier
    vocab: Vocab
    mode: TaskMode
    label_names: dict[int, str]
    max_len: int
    device: torch.device
    encoding_version: str = "balanced_v2"
    run_id: str | None = None
    dataset_id: str | None = None
    training_history: list[dict[str, float | int]] = field(default_factory=list)
    selection_metric: str = "accuracy"
    embedding_metadata: dict[str, Any] = field(default_factory=lambda: {"kind": "scratch"})

    def __post_init__(self) -> None:
        spec = dataset_for_mode(self.mode, self.dataset_id)
        self.dataset_id = spec.id
        if self.model.architecture == "b" and input_mode_for(self.mode) != "pair":
            raise ValueError("Bi-encoder is only valid for pair inputs")
        if self.max_len < 1:
            raise ValueError("max_len must be positive")
        if self.mode in {"text", "pair"} and self.label_names != spec.label_names:
            raise ValueError("label_names must match the dataset schema")

    def input_coverage(self, texts: TextBatch) -> list[dict[str, int | bool]]:
        """Report token counts retained under the model input limit.

        Args:
            texts: Sentences or premise/hypothesis pairs to tokenize.

        Returns:
            Per-input total and retained token counts plus a truncation flag.
        """
        totals = []
        if input_mode_for(self.mode) == "text":
            totals = [len(tokenize(str(text))) for text in texts]
        else:
            totals = [len(tokenize(p)) + len(tokenize(h)) + 1 for p, h in texts]
        return [
            {
                "total_tokens": n,
                "retained_tokens": min(n, self.max_len),
                "truncated": n > self.max_len,
            }
            for n in totals
        ]

    def predict_proba(self, texts: TextBatch) -> NDArray[np.floating]:
        """Predict class probabilities without recording gradients.

        Args:
            texts: Sentences or premise/hypothesis pairs matching the model mode.

        Returns:
            Probability array with shape (batch size, number of classes).
        """
        self.model.eval()
        input_ids, lengths = self._encode_batch(texts)
        input_ids = input_ids.to(self.device)
        lengths = lengths.to(self.device)
        with torch.no_grad():
            logits = self.model(input_ids, lengths)
            probs = torch.softmax(logits, dim=-1)
        return probs.cpu().numpy()

    def predict(self, texts: TextBatch) -> NDArray[np.int_]:
        """Predict numeric class labels for a batch.

        Args:
            texts: Sentences or premise/hypothesis pairs matching the model mode.

        Returns:
            Most probable class index for each input.
        """
        probs = self.predict_proba(texts)
        return probs.argmax(axis=1).astype(np.int_)

    def encode_for_attribution(self, texts: TextBatch) -> AttributionBatch:
        """Encode texts with fixed original masks and source spans.

        Args:
            texts: Nonempty batch of strings or NLI pairs matching the model.

        Returns:
            Token IDs, sequence masks, visible word spans and truncation metadata.
        """
        return bilstm_attribution_batch(self, texts)

    def attribution_embeddings(self, batch: AttributionBatch) -> tuple[Tensor, Tensor]:
        """Build original and PAD-reference embeddings without parameter gradients.

        Args:
            batch: Encoded input with structural-token flags.

        Returns:
            Detached input and baseline embeddings. Structural tokens stay unchanged.
        """
        with torch.no_grad():
            actual = self.model.embedding(batch.input_ids)
            padding = self.model.embedding.weight[self.vocab.pad_id].expand_as(actual)
            baseline = torch.where(batch.special_mask.unsqueeze(-1), actual, padding)
        return actual, baseline

    def attribution_logits(self, embedded: Tensor, batch: AttributionBatch) -> Tensor:
        """Return differentiable logits in eval mode with original masks.

        Args:
            embedded: Input or interpolated embedding tensor.
            batch: Original encoding whose lengths and pooling mask are preserved.

        Returns:
            Logits with gradients enabled. CUDA uses the native LSTM path because
            cuDNN inference-mode RNNs do not record the state needed by backward.
        """
        self.model.eval()
        context = torch.backends.cudnn.flags(enabled=False) if embedded.is_cuda else nullcontext()
        with context:
            return self.model.forward_from_embeddings(
                embedded, batch.lengths, batch.pooling_mask, batch.model_inputs.get("segment_ids")
            )

    def _encode_batch(self, texts: TextBatch) -> tuple[Tensor, Tensor]:
        sequences: list[list[int]] = []
        if input_mode_for(self.mode) == "text":
            for text in texts:  # type: ignore[assignment]
                tokens = tokenize(str(text))
                sequences.append(self.vocab.encode(tokens, max_len=self.max_len))
        else:
            for item in texts:
                premise, hypothesis = item  # type: ignore[misc]
                sequences.append(
                    encode_pair(
                        str(premise),
                        str(hypothesis),
                        self.vocab,
                        max_len=self.max_len,
                        version=self.encoding_version,
                    )
                )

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
        """Save model weights, vocabulary and checkpoint metadata.

        Args:
            path: Destination checkpoint; parent directories are created as needed.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "mode": self.mode,
            "run_id": self.run_id,
            "dataset_id": self.dataset_id,
            "training_history": self.training_history,
            "selection_metric": self.selection_metric,
            "embedding_metadata": self.embedding_metadata,
            "max_len": self.max_len,
            "encoding_version": self.encoding_version,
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
                "embedding_trainable": self.model.embedding.weight.requires_grad,
                "architecture": self.model.architecture,
                "sep_id": self.model.sep_id,
            },
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path | str, *, device: torch.device | None = None) -> BiLSTMPredictProba:
        """Restore a BiLSTM wrapper from a checkpoint.

        Args:
            path: Saved checkpoint to load.
            device: Target device, defaulting to CPU.

        Returns:
            Restored wrapper with the checkpoint encoding version and label schema.
        """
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
            encoding_version=payload.get("encoding_version", "legacy_v1"),
            run_id=payload.get("run_id"),
            dataset_id=payload.get("dataset_id"),
            training_history=payload.get("training_history", []),
            selection_metric=payload.get("selection_metric", "accuracy"),
            embedding_metadata=payload.get("embedding_metadata", {"kind": "scratch"}),
        )
