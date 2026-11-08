"""Validate a local vector file and record its exact pretrained source manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from common.runs import fingerprint_files
from neural.embeddings import initialize_pretrained
from neural.vocab import Vocab


def main() -> None:
    """Write a new provenance JSON after checking every vector and the source hash."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--kind", choices=["glove", "fasttext"], required=True)
    parser.add_argument("--language", choices=["en", "pl"], required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--dimension", type=int, default=300)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.dimension < 1:
        parser.error("dimension must be positive")
    if args.output.exists():
        parser.error("output already exists; use a new manifest path")
    path = args.vectors.resolve()
    metadata = {
        "path": str(path),
        "kind": args.kind,
        "language": args.language,
        "source": args.source,
        "version": args.version,
        "sha256": fingerprint_files([path], path.parent)[path.name]["sha256"],
        "trainable": not args.freeze,
    }
    vocab = Vocab()
    proof = initialize_pretrained(
        torch.zeros(len(vocab), args.dimension), vocab, metadata, language=args.language
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "manifest": str(args.output),
                "source_vectors": proof["source_vectors"],
                "dimension": proof["dimension"],
                "sha256": metadata["sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
