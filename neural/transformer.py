"""Shared DistilBERT/HerBERT inference, embedding gradients and local checkpoints."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from common.interface import TextBatch
from common.tasks import get_dataset
from neural.attribution import AttributionBatch
from neural.transformer_encoding import encode_transformer


@dataclass
class TransformerPredictProba:
    """Native transformer inputs and fixed-mask attribution under one model API."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    dataset_id: str
    max_len: int
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    batch_size: int = 32
    run_id: str | None = None
    checkpoint_role: str = "prototype"
    model_source: str | None = None
    source_revision: str | None = None

    def __post_init__(self) -> None:
        spec = get_dataset(self.dataset_id)
        expected = "distilbert" if spec.language == "en" else "bert"
        if self.model.config.model_type != expected:
            raise ValueError("Model architecture does not match the dataset family")
        labels = {int(k): str(v).casefold() for k, v in self.model.config.id2label.items()}
        if labels != spec.label_names:
            raise ValueError("Model label order must match the canonical dataset label schema")
        if not getattr(self.tokenizer, "is_fast", False) or self.tokenizer.pad_token_id is None:
            raise ValueError("A fast tokenizer with padding and offset support is required")
        minimum = self.tokenizer.num_special_tokens_to_add(pair=spec.task_type == "nli")
        maximum = min(self.model.config.max_position_embeddings, self.tokenizer.model_max_length)
        if type(self.max_len) is not int or not minimum <= self.max_len <= maximum:
            raise ValueError("Input limit is outside tokenizer/model position limits")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("Batch size must be positive")
        if self.checkpoint_role not in {"prototype", "fine_tuned"}:
            raise ValueError("Unknown checkpoint role")
        if self.checkpoint_role == "fine_tuned" and not self.run_id:
            raise ValueError("Own fine-tuning requires a training run ID")
        if hasattr(self.model, "set_attn_implementation"):
            self.model.set_attn_implementation("eager")
        elif self.model.config._attn_implementation != "eager":
            raise ValueError("Create the model with attn_implementation='eager'")
        self.model.to(self.device).eval()

    @property
    def label_names(self) -> dict[int, str]:
        """Return class names in canonical output-column order."""
        return get_dataset(self.dataset_id).label_names

    def encode_for_attribution(self, texts: TextBatch) -> AttributionBatch:
        """Encode original inputs with offset, segment and truncation metadata.

        Args:
            texts: Nonempty batch of strings or premise/hypothesis pairs.

        Returns:
            Native token inputs with original masks and token-to-source mapping.
        """
        return encode_transformer(self, texts)

    def input_coverage(self, texts: TextBatch) -> list[dict[str, int | bool]]:
        """Report original and retained native token counts, including structural tokens.

        Args:
            texts: Sentences or NLI pairs matching the dataset.

        Returns:
            Coverage for each input under this tokenizer and limit.
        """
        return self.encode_for_attribution(texts).coverage if texts else []

    def attribution_embeddings(self, batch: AttributionBatch) -> tuple[Tensor, Tensor]:
        """Return detached word embeddings and a PAD baseline with fixed structure.

        Args:
            batch: Original encoded input.

        Returns:
            Actual and reference embeddings before positions, token types and LayerNorm.
        """
        with torch.no_grad():
            embedding = self.model.get_input_embeddings()
            actual = embedding(batch.input_ids)
            pad = embedding.weight[self.tokenizer.pad_token_id].expand_as(actual)
            baseline = torch.where(batch.special_mask.unsqueeze(-1), actual, pad)
        return actual, baseline

    def attribution_logits(self, embedded: Tensor, batch: AttributionBatch) -> Tensor:
        """Return differentiable logits using fixed native masks and absolute positions.

        Args:
            embedded: Original or interpolated word embeddings.
            batch: Original attention, position and token-type inputs.

        Returns:
            Class logits without disabling autograd or enabling dropout.
        """
        if embedded.ndim != 3 or embedded.shape[:2] != batch.input_ids.shape:
            raise ValueError("Embedding shape does not match the original encoded batch")
        self.model.eval()
        return self.model(
            inputs_embeds=embedded, attention_mask=batch.attention_mask, **batch.model_inputs
        ).logits

    def predict_proba(self, texts: TextBatch) -> NDArray[np.floating]:
        """Predict bounded batches without retaining gradient graphs.

        Args:
            texts: Strings or NLI pairs in the model's canonical dataset format.

        Returns:
            Class probabilities of shape (examples, classes).
        """
        self.model.eval()
        probabilities = []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = self.encode_for_attribution(texts[start : start + self.batch_size])
                logits = self.model(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    **batch.model_inputs,
                ).logits
                probabilities.append(logits.softmax(-1).cpu().numpy())
        return (
            np.concatenate(probabilities)
            if probabilities
            else np.empty((0, len(self.label_names)), dtype=np.float32)
        )

    def predict(self, texts: TextBatch) -> NDArray[np.int_]:
        """Return class indices for the provided inputs.

        Args:
            texts: Strings or NLI pairs.

        Returns:
            Predicted class indices in the canonical label schema.
        """
        return self.predict_proba(texts).argmax(-1).astype(np.int_)

    def get_attentions(self, texts: TextBatch) -> tuple[Tensor, ...]:
        """Return real eager-attention matrices for a batch.

        Args:
            texts: Original model inputs.

        Returns:
            Attention tensors, one per layer, of shape (batch, heads, tokens, tokens).

        Raises:
            RuntimeError: If the backend fails to expose attention.
        """
        batch = self.encode_for_attribution(texts)
        self.model.eval()
        with torch.no_grad():
            output = self.model(
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                output_attentions=True,
                **batch.model_inputs,
            )
        if output.attentions is None or not output.attentions:
            raise RuntimeError("Model did not return attention matrices")
        return tuple(attention.detach() for attention in output.attentions)

    def save(self, path: Path | str) -> None:
        """Save model, tokenizer and wrapper metadata into a fresh local directory.

        Args:
            path: Destination checkpoint directory, which must not exist.

        Raises:
            FileExistsError: If saving would replace an existing checkpoint.
        """
        path = Path(path)
        if path.exists():
            raise FileExistsError(f"Checkpoint already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "schema_version": 1,
            "dataset_id": self.dataset_id,
            "max_len": self.max_len,
            "label_names": self.label_names,
            "batch_size": self.batch_size,
            "run_id": self.run_id,
            "checkpoint_role": self.checkpoint_role,
            "model_source": self.model_source,
            "source_revision": self.source_revision,
        }
        with tempfile.TemporaryDirectory(prefix=".transformer-", dir=path.parent) as staging:
            directory = Path(staging) / "checkpoint"
            self.model.save_pretrained(directory)
            self.tokenizer.save_pretrained(directory)
            (directory / "xai_wrapper.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
            )
            if path.exists():
                raise FileExistsError(f"Checkpoint already exists: {path}")
            directory.rename(path)

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path,
        *,
        dataset_id: str,
        max_len: int,
        device: torch.device | None = None,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> TransformerPredictProba:
        """Load an external classifier as a prototype with explicit dataset semantics.

        Args:
            source: Hugging Face ID or local native checkpoint directory.
            dataset_id: Dataset whose exact class order the classifier must match.
            max_len: Input limit used by this experiment.
            device: Optional target device, defaulting to CPU.
            revision: Optional pinned model/tokenizer revision.
            local_files_only: Prevent network access for cached prototypes.

        Returns:
            Prototype wrapper; this does not claim a new project fine-tuning run.
        """
        options = {
            "revision": revision,
            "local_files_only": local_files_only,
            "trust_remote_code": False,
        }
        tokenizer = AutoTokenizer.from_pretrained(source, **options)
        model = AutoModelForSequenceClassification.from_pretrained(
            source, attn_implementation="eager", **options
        )
        return cls(
            model,
            tokenizer,
            dataset_id,
            max_len,
            device or torch.device("cpu"),
            model_source=str(source),
            source_revision=revision,
        )

    @classmethod
    def load(
        cls, path: Path | str, *, device: torch.device | None = None
    ) -> TransformerPredictProba:
        """Restore a project checkpoint with its tokenizer, labels and input protocol.

        Args:
            path: Checkpoint directory containing xai_wrapper.json.
            device: Optional target device, defaulting to CPU.

        Returns:
            Wrapper whose label schema and provenance match the saved metadata.

        Raises:
            ValueError: If wrapper metadata is unsupported or the label schema changed.
        """
        path = Path(path)
        metadata = json.loads((path / "xai_wrapper.json").read_text(encoding="utf-8"))
        spec = get_dataset(metadata["dataset_id"])
        if metadata.get("schema_version") != 1 or metadata["label_names"] != {
            str(k): v for k, v in spec.label_names.items()
        }:
            raise ValueError("Invalid wrapper metadata or label schema")
        wrapper = cls.from_pretrained(
            path,
            dataset_id=spec.id,
            max_len=metadata["max_len"],
            device=device,
            local_files_only=True,
        )
        wrapper.batch_size = metadata["batch_size"]
        wrapper.run_id = metadata["run_id"]
        wrapper.checkpoint_role = metadata["checkpoint_role"]
        wrapper.model_source = metadata["model_source"]
        wrapper.source_revision = metadata["source_revision"]
        wrapper.__post_init__()
        return wrapper
