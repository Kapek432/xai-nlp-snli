"""Plan, validation-tune and train isolated BiLSTM embedding variants."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from common.config import load_config
from neural.bilstm_experiments import run_variants


def main() -> None:
    """Execute one phase; default planning never starts training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/bilstm_variants.yaml")
    parser.add_argument("--dataset", choices=["sst2", "snli", "polemo2", "cdsc_e"], required=True)
    parser.add_argument("--embedding", choices=["scratch", "glove", "fasttext"], required=True)
    parser.add_argument(
        "--embedding-config", type=Path, help="JSON provenance for a local vector file"
    )
    parser.add_argument("--phase", choices=["plan", "tune", "train"], default="plan")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--architecture", choices=["text", "a", "b"])
    parser.add_argument("--seed", type=int, help="Train one declared final replica")
    parser.add_argument("--max-new-trials", type=int, help="Optional tuning batch boundary")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    source = json.loads(args.embedding_config.read_text()) if args.embedding_config else None
    if source is not None:
        path = Path(source["path"])
        source["path"] = str(path if path.is_absolute() else ROOT / path)
    result = run_variants(
        load_config(args.config),
        args.dataset,
        args.embedding,
        phase=args.phase,
        source=source,
        device=torch.device(args.device),
        seed=args.seed,
        architecture=args.architecture,
        resume=not args.no_resume,
        max_new_trials=args.max_new_trials,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
