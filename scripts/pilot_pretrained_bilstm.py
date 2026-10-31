"""Isolated small CPU cost/gradient checks using real prepared data and embeddings."""

from __future__ import annotations

import argparse
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.data import DataLoader

from common.config import load_config
from common.runs import _write_json, fingerprint_files
from common.tasks import get_dataset
from data_io.transformer_splits import load_transformer_splits
from neural.bilstm import BiLSTMClassifier, BiLSTMPredictProba
from neural.embeddings import initialize_pretrained
from neural.training import TextClassDataset, build_vocab_from_frame, collate_batch


def stratified_sample(frame, cap: int, seed: int):
    """Take a deterministic balanced, bounded sample from a single existing split."""
    size = max(1, cap // frame.label.nunique())
    parts = [
        group.sample(n=min(size, len(group)), random_state=seed)
        for _, group in frame.groupby("label", sort=True)
    ]
    import pandas as pd

    return pd.concat(parts).sample(frac=1, random_state=seed)


def run_one(dataset: str, embedding: str, architecture: str) -> dict:
    """Measure one bounded CPU run; no test data, tuning or final model publication."""
    torch.set_num_threads(4)
    torch.manual_seed(42)
    config = load_config(ROOT / "configs/bilstm_variants.yaml")
    settings = config["bilstm_variants"]
    spec = get_dataset(dataset)
    mode = "text" if spec.task_type == "sentiment" else "pair"
    splits, inputs = load_transformer_splits(
        Path(config["paths"]["data_processed"]) / dataset, dataset
    )
    vocab = build_vocab_from_frame(
        splits["train"], mode=mode, min_freq=settings["defaults"]["min_freq"]
    )
    source = None
    if embedding != "scratch":
        source_id = f"{embedding}_{spec.language}_300"
        report_path = ROOT / "results" / f"{source_id}_preparation.json"
        report = json.loads(report_path.read_text())
        current = fingerprint_files(inputs, ROOT)
        if any(report["data_fingerprints"].get(key) != value for key, value in current.items()):
            raise ValueError("Compact source does not match current training data")
        manifest = Path(report["source_manifest"])
        source = json.loads(manifest.read_text())
        inputs += [report_path, manifest, Path(source["path"])]
    inputs += [
        ROOT / name
        for name in (
            "scripts/pilot_pretrained_bilstm.py",
            "neural/bilstm.py",
            "neural/attribution.py",
            "neural/training.py",
            "neural/embeddings.py",
            "neural/tokenizer.py",
            "neural/vocab.py",
            "neural/encoding.py",
        )
    ]
    fingerprints = fingerprint_files(inputs, ROOT)
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=300,
        hidden_size=128,
        num_layers=1,
        dropout=0.2,
        n_classes=len(spec.labels),
        pad_id=vocab.pad_id,
        sep_id=vocab.sep_id,
        architecture="b" if architecture == "b" else "a",
    )
    start = time.perf_counter()
    initialization = (
        initialize_pretrained(model.embedding.weight, vocab, source, language=spec.language)
        if source
        else {"kind": "scratch"}
    )
    initialization_seconds = time.perf_counter() - start
    max_len = settings["datasets"][dataset]["max_len"]
    frames = {
        name: stratified_sample(frame, 256 if name == "train" else 64, 42)
        for name, frame in splits.items()
    }
    loaders = {
        name: DataLoader(
            TextClassDataset(frame, vocab, mode=mode, max_len=max_len),
            batch_size=32,
            shuffle=False,
            collate_fn=lambda batch: collate_batch(batch, pad_id=vocab.pad_id),
        )
        for name, frame in frames.items()
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    timings, lengths_seen = [], []
    model.train()
    for ids, lengths, labels in loaders["train"]:
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = model(ids, lengths)
        loss = criterion(logits, labels)
        loss.backward()
        if not torch.isfinite(loss) or any(
            p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()
        ):
            raise ValueError("Nonfinite training loss/gradient")
        optimizer.step()
        timings.append(time.perf_counter() - start)
        lengths_seen.extend(lengths.tolist())
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Nonfinite trained parameters")
    model.eval()
    start = time.perf_counter()
    with torch.no_grad():
        for ids, lengths, _ in loaders["val"]:
            probabilities = model(ids, lengths).softmax(-1)
            torch.testing.assert_close(probabilities.sum(-1), torch.ones(len(ids)))
            if not torch.isfinite(probabilities).all():
                raise ValueError("Invalid validation probabilities")
    validation_seconds = time.perf_counter() - start
    wrapper = BiLSTMPredictProba(
        model, vocab, mode, spec.label_names, max_len, torch.device("cpu"), dataset_id=dataset
    )
    frame = frames["val"].head(2)
    texts = frame.text.tolist() if mode == "text" else list(zip(frame.premise, frame.hypothesis))
    batch = wrapper.encode_for_attribution(texts)
    embedded, _ = wrapper.attribution_embeddings(batch)
    logits = wrapper.attribution_logits(embedded.requires_grad_(), batch)
    expected = torch.tensor(wrapper.predict_proba(texts))
    actual = logits.softmax(-1)
    torch.testing.assert_close(actual, expected)
    gradients = torch.autograd.grad(logits[:, 0].sum(), embedded)[0]
    if not torch.isfinite(gradients).all() or gradients.abs().sum() == 0:
        raise ValueError("Invalid attribution gradient")
    if fingerprint_files(inputs, ROOT) != fingerprints:
        raise ValueError("Pilot inputs changed")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "dataset": dataset,
        "embedding": embedding,
        "architecture": architecture,
        "scope": "one balanced train sample pass; CPU only; not tuning or quality evaluation",
        "seed": 42,
        "device": "cpu",
        "threads": 4,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "max_len": max_len,
        "batch_size": 32,
        "hidden_size": 128,
        "embed_dim": 300,
        "vocabulary_size": len(vocab),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "samples": {
            name: {
                "rows": len(frame),
                "class_counts": frame.label.value_counts().to_dict(),
                "original_row_indices": frame.index.tolist(),
            }
            for name, frame in frames.items()
        },
        "training_batches": len(timings),
        "batch_seconds": timings,
        "first_batch_seconds": timings[0],
        "median_batch_seconds": statistics.median(timings),
        "training_seconds": sum(timings),
        "validation_forward_seconds": validation_seconds,
        "initialization_seconds": initialization_seconds,
        "max_retained_length": max(lengths_seen),
        "median_retained_length": statistics.median(lengths_seen),
        "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "rss_scope": "whole isolated worker, including full train/val data and vocabulary",
        "initialization": initialization,
        "prediction_parity_max_abs": float((actual.detach() - expected).abs().max()),
        "finite_training_and_attribution_gradients": True,
        "input_fingerprints": fingerprints,
    }


def main() -> None:
    """Run each variant in a fresh subprocess to isolate peak RSS measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--dataset", choices=["sst2", "snli", "polemo2", "cdsc_e"])
    parser.add_argument("--embedding", choices=["scratch", "glove", "fasttext"], default="scratch")
    parser.add_argument("--architecture", choices=["text", "a", "b"], default="text")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.all:
        runs = []
        directory = ROOT / "results/large/embedding_pilot"
        directory.mkdir(parents=True, exist_ok=True)
        for dataset in ("sst2", "snli", "polemo2", "cdsc_e"):
            spec = get_dataset(dataset)
            for architecture in ["a", "b"] if spec.task_type == "nli" else ["text"]:
                for embedding in (
                    ["scratch", "glove", "fasttext"]
                    if spec.language == "en"
                    else ["scratch", "fasttext"]
                ):
                    path = directory / f"{dataset}--{architecture}--{embedding}.json"
                    subprocess.run(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--dataset",
                            dataset,
                            "--architecture",
                            architecture,
                            "--embedding",
                            embedding,
                            "--output",
                            str(path),
                        ],
                        check=True,
                    )
                    runs.append(json.loads(path.read_text()))
                    print(
                        f"Completed {len(runs)}/15: {dataset}/{architecture}/{embedding}",
                        flush=True,
                    )
        output = args.output or ROOT / "results/bilstm_embedding_cost_pilot.json"
        _write_json(
            output,
            {
                "complete": len(runs) == 15,
                "runs": runs,
                "limitation": "CPU pilot; no GPU/VRAM or full-epoch extrapolation",
            },
        )
    else:
        from common.experiments import ModelVariant

        if not args.dataset or not args.output:
            parser.error("worker requires dataset and output")
        ModelVariant(args.dataset, "bilstm", args.architecture, args.embedding)
        result = run_one(args.dataset, args.embedding, args.architecture)
        _write_json(args.output, result)


if __name__ == "__main__":
    main()
