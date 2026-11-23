"""Run paired, one-factor Transformer IG ablations on a validation or held-out test sample."""

from __future__ import annotations

import argparse
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from statistics import fmean

import pandas as pd
import torch

from api.settings import load_settings
from common.config import PROJECT_ROOT, load_config
from common.runs import _write_json, fingerprint_files
from common.tasks import get_dataset
from eval.bootstrap import paired_mean_difference
from eval.faithfulness import evaluate_faithfulness
from explain.ig import explain_ig
from neural.transformer import TransformerPredictProba

MODELS = {
    "sst2": "distilbert_sst2",
    "snli": "distilbert_snli",
    "polemo2": "herbert_polemo2",
    "cdsc_e": "herbert_cdsc_e",
}
METRICS = ("comprehensiveness", "sufficiency")
REMOVALS = ("delete", "mask")
K_VALUES = (1, 5, 10, 20, 50)


class AblationModel(TransformerPredictProba):
    """Reuse native inference while changing the content-only IG reference."""

    reference_embedding: torch.Tensor | None = None

    def attribution_embeddings(self, batch):
        """Keep structural embeddings fixed for all baseline variants."""
        actual, pad = super().attribution_embeddings(batch)
        if self.reference_embedding is None:
            return actual, pad
        baseline = torch.where(batch.special_mask.unsqueeze(-1), actual, self.reference_embedding)
        return actual, baseline

    def attribution_logits(self, embedded, batch):
        """Apply the same native mask and positions to each midpoint in a chunk."""
        size = embedded.shape[0]
        if size > 1 and batch.input_ids.shape[0] == 1:
            batch = replace(
                batch,
                input_ids=batch.input_ids.expand(size, -1),
                attention_mask=batch.attention_mask.expand(size, -1),
                model_inputs={
                    key: value.expand(size, -1) for key, value in batch.model_inputs.items()
                },
            )
        return super().attribution_logits(embedded, batch)


def _mean_embedding(model, train, columns):
    """Average checkpoint embeddings over retained content-token occurrences in train."""
    weight = model.model.get_input_embeddings().weight.detach()
    counts = torch.zeros(weight.shape[0], dtype=torch.int64)
    structural_ids = torch.tensor(
        [
            token
            for token in model.tokenizer.all_special_ids
            if token != model.tokenizer.unk_token_id
        ],
        dtype=torch.long,
    )
    for start in range(0, len(train), 256):
        batch = train.iloc[start : start + 256]
        encoded = model.tokenizer(
            batch[columns[0]].tolist(),
            text_pair=batch[columns[1]].tolist() if len(columns) == 2 else None,
            padding=True,
            truncation="longest_first",
            max_length=model.max_len,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        content = encoded.attention_mask.bool() & ~encoded.special_tokens_mask.bool()
        tokens = encoded.input_ids[content]
        tokens = tokens[~torch.isin(tokens, structural_ids)]
        counts += torch.bincount(tokens, minlength=len(counts))
    total = int(counts.sum())
    if not total:
        raise ValueError("Training corpus contains no retained content tokens")
    present = counts > 0
    mean = (counts[present].double() / total) @ weight[present].double()
    return mean.to(weight.dtype), total


def _conditions(config, split):
    reference = {
        "baseline": "pad",
        "aggregation": "sum",
        "score": "logit",
        "n_steps": config["explain"]["ig"]["n_steps"],
    }
    yield "reference", reference
    for factor, value in reference.items():
        for alternative in config["experiment_protocol"]["ablations"][factor]:
            if alternative != value:
                yield f"{factor}:{alternative}", {**reference, factor: alternative}

    if split == "test":
        yield "embedding_reduction:signed_max", {**reference, "embedding_reduction": "signed_max"}


def _summarize(records):
    """Compare each condition with the reference on identical input IDs."""
    reference = {
        (r["removal"], r["k_percent"], r["example_id"]): r for r in records["reference"]["metrics"]
    }
    results = {}
    for name, group in records.items():
        rows = group["metrics"]
        values = []
        for removal in REMOVALS:
            for k in K_VALUES:
                selected = [r for r in rows if (r["removal"], r["k_percent"]) == (removal, k)]
                for metric in METRICS:
                    left = {r["example_id"]: r[metric] for r in selected}
                    right = {
                        key[2]: row[metric]
                        for key, row in reference.items()
                        if key[:2] == (removal, k)
                    }
                    values.append(
                        dict(
                            removal=removal,
                            k_percent=k,
                            metric=metric,
                            mean=fmean(left.values()),
                            delta_vs_reference=paired_mean_difference(left, right),
                        )
                    )
        results[name] = dict(
            settings=group["settings"],
            mean_abs_completeness_delta=fmean(abs(row["convergence_delta"]) for row in group["ig"]),
            metrics=values,
        )
    return results


def evaluate(dataset: str, per_class: int, *, split: str = "val") -> dict:
    """Compute every configured contrast for one seed-42 Transformer."""
    config = load_config()
    checkpoint = load_settings().models[MODELS[dataset]].path
    if checkpoint is None:
        raise ValueError("Missing Transformer checkpoint")
    directory = Path(config["paths"]["data_processed"]) / dataset
    train_path, sample_path = directory / "train.parquet", directory / f"{split}.parquet"
    spec = get_dataset(dataset)
    columns = ["premise", "hypothesis"] if spec.task_type == "nli" else ["text"]
    train = pd.read_parquet(train_path, columns=columns)
    population = pd.read_parquet(sample_path, columns=[*columns, "label"])
    sample = population.groupby("label").sample(n=per_class, random_state=42).sort_index()
    if set(sample.label) != set(spec.label_names):
        raise ValueError("Sample lacks classes")
    texts = (
        sample[columns[0]].tolist()
        if len(columns) == 1
        else list(sample[columns].itertuples(index=False, name=None))
    )
    ids = [f"{dataset}:{split}:{i}" for i in sample.index]
    model = AblationModel.load(checkpoint, device=torch.device("cpu"))
    targets = model.predict_proba(texts).argmax(axis=1).tolist()
    print(f"{dataset}: {len(texts)} par lub tekstów; średni embedding treningowy", flush=True)
    mean, token_count = _mean_embedding(model, train, columns)
    baselines = {"pad": None, "zero": torch.zeros_like(mean), "mean_training_embedding": mean}
    records = {}
    for name, settings in _conditions(config, split):
        print(f"{dataset}: {name}", flush=True)
        model.reference_embedding = baselines[settings["baseline"]]
        options = {key: value for key, value in settings.items() if key != "baseline"}
        explanations = [
            explain_ig(
                model,
                [item],
                task=dataset,
                model_name=MODELS[dataset],
                target=target,
                backend="captum",
                integration_batch_size=8 if split == "test" else 1,
                **options,
            )[0]
            for item, target in zip(texts, targets, strict=True)
        ]
        if any(
            explanation.predicted_label != target
            for explanation, target in zip(explanations, targets, strict=True)
        ):
            raise ValueError("Original model prediction differs between encodings")
        metrics = []
        for removal in REMOVALS:
            for row in evaluate_faithfulness(
                model, texts, explanations, removal=removal, k_percents=list(K_VALUES)
            ):
                metrics.append({**row, "example_id": ids[row["example_index"]]})
        records[name] = dict(
            settings=settings,
            metrics=metrics,
            ig=[
                {
                    "example_id": identifier,
                    **{
                        key: explanation.metadata[key]
                        for key in (
                            "target_index",
                            "output_delta",
                            "attribution_sum",
                            "convergence_delta",
                            "elapsed_seconds",
                        )
                    },
                }
                for identifier, explanation in zip(ids, explanations, strict=True)
            ],
        )
    inputs = [
        train_path,
        sample_path,
        PROJECT_ROOT / "configs/config.yaml",
        Path(__file__).resolve(),
        *(
            PROJECT_ROOT / path
            for path in (
                "explain/ig.py",
                "common/words.py",
                "common/perturbations.py",
                "eval/faithfulness.py",
                "eval/bootstrap.py",
                "neural/transformer.py",
                "neural/transformer_encoding.py",
            )
        ),
        *(file for file in checkpoint.rglob("*") if file.is_file()),
    ]
    return dict(
        dataset=dataset,
        model=MODELS[dataset],
        checkpoint_run_id=model.run_id,
        scope="class_balanced_validation_pilot"
        if split == "val"
        else "class_balanced_test_ablation",
        split=split,
        sample_seed=42,
        per_class=per_class,
        examples=[
            dict(id=i, label=int(label), target=target)
            for i, label, target in zip(ids, sample.label, targets, strict=True)
        ],
        device="cpu",
        backend="captum",
        integration="riemann_middle",
        integration_batch_size=8 if split == "test" else 1,
        training_content_tokens=token_count,
        versions={
            package: version(package) for package in ("torch", "transformers", "captum", "pandas")
        },
        inputs=fingerprint_files(inputs, PROJECT_ROOT),
        records=records,
        summary=_summarize(records),
    )


def main() -> None:
    """Evaluate a validation pilot and save a report for each requested dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=MODELS, required=True)
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.per_class < 1 or args.threads < 1:
        parser.error("per-class and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    report = evaluate(args.dataset, args.per_class, split=args.split)
    output = (
        PROJECT_ROOT
        / "results/large/transformer_ig_ablations"
        / f"{args.split}_per_class_{args.per_class}"
        / f"{args.dataset}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, report)
    print(output, flush=True)


if __name__ == "__main__":
    main()
