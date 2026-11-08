"""Bounded real-data training and XAI memory checks on explicit CPU/CUDA devices."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import torch
import yaml

from common.experiments import ModelVariant
from common.runs import fingerprint_files
from common.tasks import get_dataset
from data_io.transformer_splits import load_transformer_splits
from neural.bilstm import BiLSTMClassifier, BiLSTMPredictProba
from neural.embeddings import initialize_pretrained
from neural.training import TextClassDataset, build_vocab_from_frame, collate_batch


def pilot_one(
    root: Path,
    dataset: str,
    embedding: str,
    architecture: str,
    *,
    device: str = "cuda",
    steps: int = 3,
) -> dict:
    """Stress the largest grid settings with longest train inputs; never score test.

    CPU is a transport/logic diagnostic only. CUDA peaks include model, gradients
    and Adam state; XAI uses the native recurrent backward required in eval mode.
    """
    ModelVariant(dataset, "bilstm", architecture, embedding)
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Requested CPU/CUDA device is unavailable")
    if type(steps) is not int or steps < 1:
        raise ValueError("Positive step count required")
    root = root.resolve()
    spec = get_dataset(dataset)
    target = torch.device(device)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    settings_path = root / "configs/bilstm_variants.yaml"
    config = yaml.safe_load(settings_path.read_text())
    settings = config["bilstm_variants"]
    defaults = {**settings["defaults"], **settings["datasets"][dataset]}
    hidden = max(settings["grid"]["hidden_size"])
    batch_size = max(settings["grid"]["batch_size"])
    if defaults["num_layers"] != 1 or defaults["embed_dim"] != 300:
        raise ValueError("Pilot currently covers one layer and 300d only")
    splits, inputs = load_transformer_splits(root / "data/processed" / dataset, dataset, ("train",))
    mode = "text" if spec.task_type == "sentiment" else "pair"
    vocab = build_vocab_from_frame(splits["train"], mode=mode, min_freq=defaults["min_freq"])
    data = TextClassDataset(splits["train"], vocab, mode=mode, max_len=defaults["max_len"])
    indices = sorted(range(len(data)), key=lambda i: (-len(data.sequences[i]), i))[:batch_size]
    if not indices:
        raise ValueError("No pilot inputs")
    ids, lengths, labels = collate_batch([data[i] for i in indices], pad_id=vocab.pad_id)
    source = None
    if embedding != "scratch":
        source_id = f"{embedding}_{spec.language}_300"
        path = root / "resources/embeddings" / f"{source_id}.json"
        source = json.loads(path.read_text())
        if source["kind"] != embedding or source["language"] != spec.language:
            raise ValueError("Mismatched embedding metadata")
        compact = root / source["path"]
        if not compact.resolve().is_relative_to(root):
            raise ValueError("Embedding path escaped portable root")
        source["path"] = str(compact)
        inputs += [path, compact]
    inputs += [
        settings_path,
        root / "neural/bilstm_cuda_pilot.py",
        root / "neural/bilstm.py",
        root / "neural/attribution.py",
        root / "neural/embeddings.py",
        root / "neural/encoding.py",
        root / "neural/training.py",
        root / "neural/tokenizer.py",
        root / "neural/vocab.py",
    ]
    before = fingerprint_files(inputs, root)
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        embed_dim=300,
        hidden_size=hidden,
        num_layers=1,
        dropout=max(settings["grid"]["dropout"]),
        n_classes=len(spec.labels),
        pad_id=vocab.pad_id,
        sep_id=vocab.sep_id,
        architecture="b" if architecture == "b" else "a",
    )
    metadata = (
        initialize_pretrained(model.embedding.weight, vocab, source, language=spec.language)
        if source
        else {"kind": "scratch"}
    )
    model.embedding.weight.requires_grad_(metadata.get("trainable", True))
    model.to(target)
    ids, lengths, labels = ids.to(target), lengths.to(target), labels.to(target)
    optimizer = torch.optim.Adam(model.parameters(), lr=min(settings["grid"]["lr"]))
    criterion = torch.nn.CrossEntropyLoss()

    def sync():
        if device == "cuda":
            torch.cuda.synchronize(target)

    def reset():
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(target)

    def peaks():
        return (
            {
                "allocated_bytes": torch.cuda.max_memory_allocated(target),
                "reserved_bytes": torch.cuda.max_memory_reserved(target),
            }
            if device == "cuda"
            else None
        )

    model.train()
    with torch.no_grad():
        model(ids, lengths)
    sync()
    reset()
    times = []
    for _ in range(steps):
        sync()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(ids, lengths), labels)
        loss.backward()
        if not torch.isfinite(loss) or any(
            p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()
        ):
            raise ValueError("Nonfinite training loss/gradient")
        optimizer.step()
        sync()
        times.append(time.perf_counter() - start)
    training_peaks = peaks()
    optimizer.zero_grad(set_to_none=True)
    wrapper = BiLSTMPredictProba(
        model, vocab, mode, spec.label_names, defaults["max_len"], target, dataset_id=dataset
    )
    frame = splits["train"].iloc[indices[:2]]
    texts = frame.text.tolist() if mode == "text" else list(zip(frame.premise, frame.hypothesis))
    expected = torch.tensor(wrapper.predict_proba(texts), device=target)
    batch = wrapper.encode_for_attribution(texts)
    actual, _ = wrapper.attribution_embeddings(batch)
    reset()
    sync()
    start = time.perf_counter()
    logits = wrapper.attribution_logits(actual.requires_grad_(), batch)
    torch.testing.assert_close(logits.softmax(-1), expected, rtol=1e-4, atol=1e-5)
    gradient = torch.autograd.grad(logits[:, 0].sum(), actual)[0]
    if not torch.isfinite(gradient).all() or gradient.abs().sum() == 0:
        raise ValueError("Invalid XAI embedding gradient")
    sync()
    xai_seconds = time.perf_counter() - start
    xai_peaks = peaks()
    if fingerprint_files(inputs, root) != before:
        raise ValueError("Pilot inputs changed")
    return {
        "dataset": dataset,
        "embedding": embedding,
        "architecture": architecture,
        "device": device,
        "cuda_validated": device == "cuda",
        "python": sys.version,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "pandas", "scikit-learn", "pyarrow")
        },
        "torch": torch.__version__,
        "platform": platform.platform(),
        "cuda_runtime": torch.version.cuda if device == "cuda" else None,
        "gpu_name": torch.cuda.get_device_name(target) if device == "cuda" else None,
        "gpu_total_memory": torch.cuda.get_device_properties(target).total_memory
        if device == "cuda"
        else None,
        "seed": 42,
        "threads": 4,
        "hidden_size": hidden,
        "embed_dim": 300,
        "batch_size_requested": batch_size,
        "batch_size_actual": len(indices),
        "max_len": defaults["max_len"],
        "retained_lengths": lengths.cpu().tolist(),
        "row_positions": indices,
        "selection": "longest_retained_train_inputs_ties_by_row",
        "training_step_seconds": times,
        "training_peaks": training_peaks,
        "xai_backward_seconds": xai_seconds,
        "xai_peaks": xai_peaks,
        "xai_scope": "two long examples, one logit gradient; not full multi-step IG memory",
        "prediction_parity_max_abs": float((logits.softmax(-1).detach() - expected).abs().max()),
        "embedding_metadata": metadata,
        "input_fingerprints": before,
        "scope": "cost/gradient pilot only; no quality metrics or model publication",
    }
