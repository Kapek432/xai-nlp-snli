"""Native transformer fine-tuning with validation-only selection and exact accumulation."""

from __future__ import annotations

import logging
import math
from itertools import islice
from time import perf_counter
from typing import Any

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase, get_linear_schedule_with_warmup

from common.interface import TextBatch, TextInput
from common.seed import set_seed
from common.tasks import get_dataset
from data_io.validation import validate_split_separation
from neural.transformer import TransformerPredictProba
from neural.transformer_encoding import native_transformer_inputs

logger = logging.getLogger(__name__)


def frame_inputs(frame: pd.DataFrame, dataset_id: str) -> TextBatch:
    """Extract the dataset's native text shape without coercing missing values.

    Args:
        frame: Prepared dataframe.
        dataset_id: Dataset whose input schema applies.

    Returns:
        Strings for sentiment or premise/hypothesis pairs for NLI.
    """
    if get_dataset(dataset_id).task_type == "sentiment":
        return frame.text.tolist()
    return list(zip(frame.premise, frame.hypothesis, strict=True))


class _FrameDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, dataset_id: str) -> None:
        self.inputs = frame_inputs(frame, dataset_id)
        self.labels = frame.label.tolist()

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int) -> tuple[TextInput, int]:
        return self.inputs[index], int(self.labels[index])


def _collate(items: list[tuple[TextInput, int]]) -> list[tuple[TextInput, int]]:
    return items


def validate_hparams(parameters: dict[str, Any]) -> None:
    """Reject invalid optimizer, accumulation and selection settings before allocation.

    Args:
        parameters: Resolved training settings.

    Raises:
        ValueError: If a required setting is missing, nonfinite or outside its range.
    """
    integers = ("epochs", "patience", "batch_size", "gradient_accumulation", "max_len")
    if any(type(parameters.get(k)) is not int or parameters[k] < 1 for k in integers):
        raise ValueError("Training budgets and lengths must be positive integers")
    for key in ("learning_rate", "max_grad_norm", "weight_decay", "warmup_ratio"):
        if not isinstance(parameters.get(key), (int, float)) or not math.isfinite(parameters[key]):
            raise ValueError(f"Invalid finite hyperparameter: {key}")
    if (
        parameters["learning_rate"] <= 0
        or parameters["max_grad_norm"] <= 0
        or parameters["weight_decay"] < 0
    ):
        raise ValueError("Learning rate and gradient norm must be positive; decay nonnegative")
    if not 0 <= parameters["warmup_ratio"] < 1 or parameters.get("selection_metric") not in {
        "accuracy",
        "f1_macro",
    }:
        raise ValueError("Invalid warmup or validation selection metric")


def evaluate_transformer(wrapper: TransformerPredictProba, frame: pd.DataFrame) -> dict[str, Any]:
    """Evaluate all examples with a fixed class schema and no gradient graph.

    Args:
        wrapper: Selected transformer checkpoint.
        frame: Labeled split to score.

    Returns:
        Global accuracy/F1, sample count, class report and confusion matrix.
    """
    spec = get_dataset(wrapper.dataset_id)
    if frame.empty or not frame.label.isin(spec.label_names).all():
        raise ValueError("Evaluation requires nonempty data with valid labels")
    predicted = wrapper.predict(frame_inputs(frame, spec.id))
    labels = list(spec.label_names)
    return {
        "accuracy": float(accuracy_score(frame.label, predicted)),
        "f1_macro": float(
            f1_score(frame.label, predicted, labels=labels, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(frame.label, predicted, labels=labels, average="weighted", zero_division=0)
        ),
        "n": len(frame),
        "classification_report": classification_report(
            frame.label,
            predicted,
            labels=labels,
            target_names=list(spec.labels),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(frame.label, predicted, labels=labels).tolist(),
    }


def _train_epoch(
    wrapper: TransformerPredictProba,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    parameters: dict[str, Any],
) -> tuple[float, int]:
    wrapper.model.train()
    iterator = iter(loader)
    loss_sum, examples, updates = 0.0, 0, 0
    while group := list(islice(iterator, parameters["gradient_accumulation"])):
        optimizer.zero_grad(set_to_none=True)
        group_size = sum(len(micro) for micro in group)
        for micro in group:
            texts = [item[0] for item in micro]
            labels = torch.tensor(
                [item[1] for item in micro], dtype=torch.long, device=wrapper.device
            )
            logits = wrapper.model(**native_transformer_inputs(wrapper, texts)).logits
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite training loss")
            (loss * len(micro) / group_size).backward()
            loss_sum += float(loss.detach()) * len(micro)
            examples += len(micro)
        torch.nn.utils.clip_grad_norm_(
            wrapper.model.parameters(), parameters["max_grad_norm"], error_if_nonfinite=True
        )
        optimizer.step()
        scheduler.step()
        updates += 1
    return loss_sum / examples, updates


def _fit_epochs(
    wrapper: TransformerPredictProba,
    loader: DataLoader,
    validation: pd.DataFrame,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    decay, no_decay = [], []
    for parameter in wrapper.model.parameters():
        if parameter.requires_grad:
            (decay if parameter.ndim > 1 else no_decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": parameters["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=parameters["learning_rate"],
    )
    total_steps = (
        math.ceil(len(loader) / parameters["gradient_accumulation"]) * parameters["epochs"]
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * parameters["warmup_ratio"]), total_steps
    )
    best_score, best_epoch, stale, updates = -math.inf, 0, 0, 0
    best_state, best_metrics, history = None, None, []
    for epoch in range(1, parameters["epochs"] + 1):
        started = perf_counter()
        loss, count = _train_epoch(wrapper, loader, optimizer, scheduler, parameters)
        updates += count
        metrics = evaluate_transformer(wrapper, validation)
        score = float(metrics[parameters["selection_metric"]])
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation score")
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss,
                "val_accuracy": metrics["accuracy"],
                "val_f1_macro": metrics["f1_macro"],
                "optimizer_updates": updates,
                "seconds": perf_counter() - started,
            }
        )
        logger.info(
            "%s epoch=%d loss=%.4f val_%s=%.4f",
            wrapper.dataset_id,
            epoch,
            loss,
            parameters["selection_metric"],
            score,
        )
        if score > best_score:
            best_score, best_epoch, best_metrics, stale = score, epoch, metrics, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in wrapper.model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= parameters["patience"]:
                break
    wrapper.model.load_state_dict(best_state)
    wrapper.model.to(wrapper.device).eval()
    return {
        "selection_split": "val",
        "selection_metric": parameters["selection_metric"],
        "best_epoch": best_epoch,
        "best_validation": best_metrics,
        "history": history,
        "optimizer_updates": updates,
        "planned_optimizer_updates": total_steps,
        "precision": "float32",
        "weight_decay_policy": "matrices_only",
    }


def fit_transformer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    splits: dict[str, pd.DataFrame],
    *,
    dataset_id: str,
    hparams: dict[str, Any],
    seed: int,
    run_id: str,
    device: torch.device,
) -> tuple[TransformerPredictProba, dict[str, Any]]:
    """Fit only train/val, restoring the earliest best validation checkpoint.

    Args:
        model: Initialized model with the canonical dataset class order.
        tokenizer: Matching native fast tokenizer.
        splits: Mapping containing train/val; any test entry is never accessed here.
        dataset_id: Prepared dataset identifier.
        hparams: Resolved optimizer, length and training budget settings.
        seed: RNG seed for optimization and data order; model initialization is seeded by caller.
        run_id: Provenance ID assigned before training.
        device: Explicit training device.

    Returns:
        Best-validation model wrapper and selection/history diagnostics. No test results.
    """
    validate_hparams(hparams)
    spec = get_dataset(dataset_id)
    primary = {name: splits[name] for name in ("train", "val")}
    for frame in primary.values():
        if frame.empty or not frame.label.isin(spec.label_names).all():
            raise ValueError("Training/validation labels must match the dataset")
    if set(primary["train"].label) != set(spec.label_names):
        raise ValueError("Training must contain every class")
    columns = ["text"] if spec.task_type == "sentiment" else ["premise", "hypothesis"]
    validate_split_separation(primary, columns=columns)
    set_seed(seed)
    model.float()
    wrapper = TransformerPredictProba(
        model,
        tokenizer,
        dataset_id,
        hparams["max_len"],
        device,
        batch_size=hparams["batch_size"],
        run_id=run_id,
        checkpoint_role="fine_tuned",
    )
    loader = DataLoader(
        _FrameDataset(primary["train"], dataset_id),
        batch_size=hparams["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=_collate,
    )
    report = _fit_epochs(wrapper, loader, primary["val"], hparams)
    report.update({"seed": seed, "device": str(device), "hyperparameters": dict(hparams)})
    return wrapper, report
