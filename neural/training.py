"""Training and evaluation helpers for BiLSTM classifiers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, f1_score
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from neural.bilstm import BiLSTMClassifier, BiLSTMPredictProba, TaskMode
from neural.tokenizer import tokenize
from neural.vocab import Vocab

logger = logging.getLogger(__name__)


@dataclass
class Metrics:
    accuracy: float
    f1_macro: float
    f1_weighted: float
    n: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "accuracy": self.accuracy,
            "f1_macro": self.f1_macro,
            "f1_weighted": self.f1_weighted,
            "n": self.n,
        }


class TextClassDataset(Dataset[dict[str, Any]]):
    """Token-id dataset for SST-2 or SNLI (SEP join)."""

    def __init__(
        self,
        frame: pd.DataFrame,
        vocab: Vocab,
        *,
        mode: TaskMode,
        max_len: int,
    ) -> None:
        self.vocab = vocab
        self.mode = mode
        self.max_len = max_len
        self.labels = frame["label"].astype(int).to_numpy()
        self.sequences: list[list[int]] = []
        for _, row in frame.iterrows():
            if mode == "sst2":
                tokens = tokenize(str(row["text"]))
                self.sequences.append(vocab.encode(tokens, max_len=max_len))
            else:
                prem = tokenize(str(row["premise"]))
                hyp = tokenize(str(row["hypothesis"]))
                budget = max(max_len - 1, 1)
                prem_ids = vocab.encode(prem)
                hyp_ids = vocab.encode(hyp)
                if len(prem_ids) + 1 + len(hyp_ids) > max_len:
                    hyp_budget = min(len(hyp_ids), budget // 2)
                    prem_budget = budget - hyp_budget
                    prem_ids = prem_ids[:prem_budget]
                    hyp_ids = hyp_ids[:hyp_budget]
                self.sequences.append(prem_ids + [vocab.sep_id] + hyp_ids)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict[str, Any]:
        seq = self.sequences[index] or [self.vocab.unk_id]
        return {"ids": seq, "label": int(self.labels[index])}


def collate_batch(
    batch: list[dict[str, Any]],
    *,
    pad_id: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pad variable-length id lists into a batch tensor."""
    lengths = torch.tensor([len(item["ids"]) for item in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    for row, item in enumerate(batch):
        seq = item["ids"]
        input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return input_ids, lengths, labels


def build_vocab_from_frame(frame: pd.DataFrame, *, mode: TaskMode, min_freq: int) -> Vocab:
    """Build vocab from train frame text columns."""
    token_seqs: list[list[str]] = []
    if mode == "sst2":
        for text in frame["text"].astype(str):
            token_seqs.append(tokenize(text))
    else:
        for _, row in frame.iterrows():
            token_seqs.append(tokenize(str(row["premise"])))
            token_seqs.append(tokenize(str(row["hypothesis"])))
    return Vocab.build(token_seqs, min_freq=min_freq)


def evaluate_loader(
    model: BiLSTMClassifier,
    loader: DataLoader[dict[str, Any]],
    device: torch.device,
) -> Metrics:
    """Compute accuracy / F1 on a dataloader."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for input_ids, lengths, labels in loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            logits = model(input_ids, lengths)
            preds = logits.argmax(dim=-1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())
    y_true_arr: NDArray[np.int_] = np.asarray(y_true, dtype=np.int_)
    y_pred_arr: NDArray[np.int_] = np.asarray(y_pred, dtype=np.int_)
    return Metrics(
        accuracy=float(accuracy_score(y_true_arr, y_pred_arr)),
        f1_macro=float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        f1_weighted=float(f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)),
        n=len(y_true_arr),
    )


def train_bilstm(
    splits: dict[str, pd.DataFrame],
    *,
    mode: TaskMode,
    label_names: dict[int, str],
    hparams: dict[str, Any],
    seed: int,
    device: torch.device | None = None,
    eval_splits: list[str] | None = None,
) -> tuple[BiLSTMPredictProba, dict[str, Metrics]]:
    """Train BiLSTM on the given splits and return wrapper + metrics.

    Args:
        splits: Mapping with at least ``train`` and ``val`` (``test`` optional).
        mode: ``sst2`` or ``snli``.
        label_names: Class index → name.
        hparams: Model/optim hyperparameters from config.
        seed: RNG seed.
        device: Torch device; auto-detected when omitted.
        eval_splits: Which splits to score after training. Defaults to all keys
            present in ``splits``. Use ``["val"]`` during grid search.

    Returns:
        Fitted ``BiLSTMPredictProba`` and per-split metrics.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = device or _resolve_device()

    embed_dim = int(hparams.get("embed_dim", 100))
    hidden_size = int(hparams.get("hidden_size", 128))
    num_layers = int(hparams.get("num_layers", 1))
    dropout = float(hparams.get("dropout", 0.3))
    max_len = int(hparams.get("max_len", 64 if mode == "sst2" else 128))
    min_freq = int(hparams.get("min_freq", 2))
    batch_size = int(hparams.get("batch_size", 64))
    lr = float(hparams.get("lr", 1e-3))
    epochs = int(hparams.get("epochs", 5))
    patience = int(hparams.get("patience", 2))

    vocab = build_vocab_from_frame(splits["train"], mode=mode, min_freq=min_freq)
    logger.info("%s vocab size=%d", mode, len(vocab))

    def make_loader(frame: pd.DataFrame, *, shuffle: bool) -> DataLoader[dict[str, Any]]:
        dataset = TextClassDataset(frame, vocab, mode=mode, max_len=max_len)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=lambda batch: collate_batch(batch, pad_id=vocab.pad_id),
        )

    train_loader = make_loader(splits["train"], shuffle=True)
    val_loader = make_loader(splits["val"], shuffle=False)

    n_classes = len(label_names)
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        n_classes=n_classes,
        pad_id=vocab.pad_id,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_state: dict[str, Tensor] | None = None
    best_val = -1.0
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for input_ids, lengths, labels in train_loader:
            input_ids = input_ids.to(device)
            lengths = lengths.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        val_metrics = evaluate_loader(model, val_loader, device)
        avg_loss = total_loss / max(n_batches, 1)
        logger.info(
            "%s epoch=%d loss=%.4f val_acc=%.4f",
            mode,
            epoch,
            avg_loss,
            val_metrics.accuracy,
        )
        if val_metrics.accuracy > best_val:
            best_val = val_metrics.accuracy
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                logger.info("%s early stop at epoch %d (patience=%d)", mode, epoch, patience)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)

    wrapper = BiLSTMPredictProba(
        model=model,
        vocab=vocab,
        mode=mode,
        label_names=label_names,
        max_len=max_len,
        device=device,
    )

    split_names = eval_splits if eval_splits is not None else list(splits.keys())
    metrics: dict[str, Metrics] = {}
    for split_name in split_names:
        frame = splits.get(split_name)
        if frame is None or len(frame) == 0:
            continue
        loader = make_loader(frame, shuffle=False)
        metrics[split_name] = evaluate_loader(model, loader, device)
        logger.info(
            "%s %-5s acc=%.4f f1_macro=%.4f n=%d",
            mode,
            split_name,
            metrics[split_name].accuracy,
            metrics[split_name].f1_macro,
            metrics[split_name].n,
        )
    return wrapper, metrics


def _resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
