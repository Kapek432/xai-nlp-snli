"""Prepare compact real vectors and train/validation coverage without reading test."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import yaml

from common.config import load_config
from common.runs import _write_json, fingerprint_files
from common.tasks import get_dataset
from data_io.transformer_splits import load_transformer_splits
from neural.embedding_preparation import prepare_vectors
from neural.embeddings import initialize_pretrained
from neural.tokenizer import tokenize
from neural.training import build_vocab_from_frame


def main() -> None:
    """Extract one source and report exact-vocabulary and occurrence coverage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-id", required=True, choices=["glove_en_300", "fasttext_en_300", "fasttext_pl_300"]
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/bilstm_variants.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    catalog = yaml.safe_load((ROOT / "configs/embedding_catalog.yaml").read_text())
    source = catalog["sources"][args.source_id]
    datasets = [
        name
        for name in ("sst2", "snli", "polemo2", "cdsc_e")
        if get_dataset(name).language == source["language"]
    ]
    prepared, wanted, inputs = {}, set(), []
    minimum = config["bilstm_variants"]["defaults"]["min_freq"]
    for name in datasets:
        spec = get_dataset(name)
        splits, paths = load_transformer_splits(
            Path(config["paths"]["data_processed"]) / name, name
        )
        inputs.extend(paths)
        mode = "text" if spec.task_type == "sentiment" else "pair"
        vocab = build_vocab_from_frame(splits["train"], mode=mode, min_freq=minimum)
        wanted.update(vocab.itos[3:])
        prepared[name] = (splits, vocab)
    before = fingerprint_files(inputs, ROOT)
    output_dir = ROOT / "data/large/embeddings/compact"
    extraction = prepare_vectors(
        args.archive.resolve(),
        kind=source["kind"],
        dimension=source["dimension"],
        wanted=wanted,
        output_dir=output_dir,
        member=source.get("member"),
    )
    metadata = {
        "kind": source["kind"],
        "language": source["language"],
        "version": source["version"] + ":train-vocab-union-v1",
        "source": source["documentation"],
        "path": extraction["path"],
        "sha256": extraction["derived_fingerprint"]["sha256"],
        "trainable": True,
    }
    retained = set()
    with Path(extraction["path"]).open(encoding="utf-8") as stream:
        if source["kind"] == "fasttext":
            next(stream)
        for line in stream:
            retained.add(line.split()[0])
    coverage = {}
    for name, (splits, vocab) in prepared.items():
        weights = torch.zeros(len(vocab), source["dimension"])
        report = initialize_pretrained(weights, vocab, metadata, language=source["language"])
        occurrence = {}
        for split, frame in splits.items():
            columns = ["text"] if "text" in frame else ["premise", "hypothesis"]
            counts = Counter(
                token
                for values in frame[columns].itertuples(index=False, name=None)
                for text in values
                for token in tokenize(text)
            )
            total = sum(counts.values())
            matched = sum(
                count for word, count in counts.items() if word in vocab.stoi and word in retained
            )
            occurrence[split] = {
                "total_tokens_before_truncation": total,
                "tokens_with_pretrained_vector": matched,
                "fraction": matched / total,
                "model_UNK_tokens": sum(n for w, n in counts.items() if w not in vocab.stoi),
            }
        coverage[name] = {"vocabulary": report, "occurrences": occurrence}
    if fingerprint_files(inputs, ROOT) != before:
        raise ValueError("Prepared train/validation data changed")
    manifest = (
        ROOT
        / "results/large/embedding_sources"
        / (args.source_id + "--" + metadata["sha256"] + ".json")
    )
    manifest.parent.mkdir(parents=True, exist_ok=True)
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("Existing source manifest differs")
    _write_json(manifest, metadata)
    report = {
        "source_id": args.source_id,
        "source_manifest": str(manifest),
        "upstream": source,
        "extraction": extraction,
        "data_fingerprints": before,
        "min_freq": minimum,
        "coverage": coverage,
        "source_fingerprints": fingerprint_files(
            [
                ROOT / name
                for name in (
                    "neural/embedding_preparation.py",
                    "neural/embeddings.py",
                    "neural/tokenizer.py",
                    "neural/training.py",
                    "scripts/prepare_pretrained_embeddings.py",
                )
            ],
            ROOT,
        ),
        "scope": "train/val only; full-source validation, train-only compact vectors; no test",
    }
    output = ROOT / "results" / (args.source_id + "_preparation.json")
    _write_json(output, report)
    print(
        json.dumps(
            {
                "report": str(output),
                "source_manifest": str(manifest),
                "source_vectors": extraction["source_vectors"],
                "compact_types": extraction["matched_union_types"],
            }
        )
    )


if __name__ == "__main__":
    main()
