"""Tune and fine-tune pinned DistilBERT/HerBERT models with resumable seed histories."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.config import load_config
from common.tasks import DATASETS
from neural.transformer_experiments import (
    ModelFactory,
    record_training_session,
    train_selected_transformer,
    tune_transformer,
)

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None, *, model_factory: ModelFactory | None = None) -> None:
    """Run one dataset or all datasets without replacing older model families.

    Args:
        argv: Optional CLI arguments.
        model_factory: Optional offline test injection; unavailable as a CLI option.
    """
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*DATASETS, "all"], required=True)
    parser.add_argument(
        "--mode", choices=["tune", "train", "tune-and-train"], default="tune-and-train"
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        choices=config["experiment_protocol"]["training_seeds"],
        default=config["experiment_protocol"]["training_seeds"],
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; enable GPU or explicitly select --device cpu")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Training seeds cannot repeat")
    device = torch.device(args.device)
    for dataset in DATASETS if args.dataset == "all" else [args.dataset]:
        if args.mode in {"tune", "tune-and-train"}:
            selection = tune_transformer(
                config, dataset, device, model_factory=model_factory, resume=args.resume
            )
        else:
            path = (
                Path(config["paths"]["results"])
                / "transformer_training"
                / dataset
                / "selection.json"
            )
            selection = json.loads(path.read_text())
        record_training_session(config, dataset, selection)
        if args.mode in {"train", "tune-and-train"}:
            for seed in args.seeds:
                result = train_selected_transformer(
                    config, dataset, seed, device, model_factory=model_factory, resume=args.resume
                )
                session = record_training_session(config, dataset, selection, result)
                logger.info(
                    "%s seed=%d run=%s completed=%s",
                    dataset,
                    seed,
                    result["run_id"],
                    sorted(session["finals"]),
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
