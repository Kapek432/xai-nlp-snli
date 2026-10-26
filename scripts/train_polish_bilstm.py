"""Train a Polish scratch BiLSTM from prepared data (prefer Colab GPU)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from common.config import load_config
from neural.polish_training import train_polish_bilstm


def main(argv: list[str] | None = None) -> None:
    """Parse CLI options and train the selected Polish BiLSTM.

    Args:
        argv: Optional CLI argument list; defaults to process arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("polemo2", "cdsc_e"), required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), help="Default: auto-detect")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; enable a GPU runtime")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS requested but unavailable")
    run_id = train_polish_bilstm(
        load_config(args.config),
        args.dataset,
        device=torch.device(args.device) if args.device else None,
    )
    print(f"Completed {args.dataset} BiLSTM: {run_id}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
