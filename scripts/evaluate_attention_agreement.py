"""Compare raw attention and rollout with published word-level IG on shared test inputs."""

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from common.config import PROJECT_ROOT, load_config
from common.perturbations import top_k_indices
from common.runs import fingerprint_files
from common.words import aggregate_token_scores
from data_io.explain_subsets import load_explain_subsets
from eval.bootstrap import paired_mean_difference
from eval.explanation_store import digest
from eval.published_jobs import load_published_job
from eval.xai_figure_data import fingerprint
from explain.attention import rollout_matrix
from neural.transformer import TransformerPredictProba

DATASETS = ("sst2", "snli")
SEEDS = (42, 43, 44)
METHODS = ("ig", "attention_rollout")
ATTR_FIELDS = ("segment", "start", "end", "word")


def _sources(dataset, cohort_files):
    root = PROJECT_ROOT
    proof = json.loads((root / f"results/{dataset}_xai_import_verification.json").read_text())
    restored = root / proof.get("restored_root", ".")
    provenance = root / proof["provenance_directory"] if dataset == "sst2" else restored
    manifest = provenance / "xai_evaluation_output_manifest.json"
    archive = json.loads(manifest.read_text())
    if (
        not proof["status"]["complete"]
        or not archive["complete"]
        or archive["dataset_id"] != dataset
        or (dataset == "sst2" and digest(archive) != proof["output_manifest_sha256"])
    ):
        raise ValueError(f"Incomplete or invalid import for {dataset}")

    jobs = {}
    for job_id in archive["job_ids"]:
        directory = restored / "results/experiments" / job_id
        path = directory / "explanation_evaluation_run.json"
        definition = json.loads(path.read_text())["experiment"]
        params = definition["parameters"]
        method = definition["method"]
        if method not in METHODS or params["cost_pilot"]:
            continue
        key = (definition["training_seed"], method)
        if (
            key in jobs
            or definition["experiment_id"] != job_id
            or definition["variant"]["dataset_id"] != dataset
            or params["cohort_files"] != cohort_files
            or params["method_options"]["aggregation"] != "sum"
        ):
            raise ValueError(f"Unexpected publication: {job_id}")
        for file in (path, directory / "summary.json", directory / "examples.jsonl"):
            if fingerprint(file) != archive["files"][file.relative_to(restored).as_posix()]:
                raise ValueError(f"Published artifact differs from archive: {file}")
        jobs[key] = load_published_job(directory, include_attributions=True)
    if set(jobs) != {(seed, method) for seed in SEEDS for method in METHODS}:
        raise ValueError(f"Incomplete comparison matrix for {dataset}")
    return jobs, fingerprint(manifest)


def _project(batch, index, scores):
    token_words = batch.token_words[index]
    return aggregate_token_scores(
        batch.source_words[index],
        scores.tolist(),
        offsets=[(word.start, word.end) if word is not None else (0, 0) for word in token_words],
        segments=[word.segment if word is not None else None for word in token_words],
        special_mask=batch.special_mask[index].tolist(),
        aggregation="sum",
        projection=batch.word_projection,
        complete_words=batch.complete_words[index],
    )


def _compare(model, cases, ig, rollout, dataset, seed):
    records = []
    max_drift = 0.0
    for start in range(0, len(cases), 16):
        rows = cases[start : start + 16]
        items = [row.text if dataset == "sst2" else (row.premise, row.hypothesis) for row in rows]
        batch = model.encode_for_attribution(items)
        if not bool((batch.input_ids[:, 0] == model.tokenizer.cls_token_id).all()):
            raise ValueError("Source position zero must contain native CLS")
        attentions = model.get_attentions(items)
        raw_scores = attentions[-1][:, :, 0, :].double().mean(dim=1)
        local_rollout = rollout_matrix(attentions, batch.attention_mask)[:, 0, :]
        for i, (row, item) in enumerate(zip(rows, items, strict=True)):
            example_id = row.example_id
            examples = [job.examples[example_id] for job in (ig, rollout)]
            if (
                any(
                    (ex["label"], ex["input_sha256"]) != (row.label, digest(item))
                    for ex in examples
                )
                or examples[0]["target_index"] != examples[1]["target_index"]
            ):
                raise ValueError(f"Published inputs or targets differ for {example_id}")
            raw = _project(batch, i, raw_scores[i])
            local = _project(batch, i, local_rollout[i])
            saved = [example["attributions"] for example in examples]
            layouts = [
                [tuple(word[field] for field in ATTR_FIELDS) for word in attrs] for attrs in saved
            ] + [[tuple(getattr(word, field) for field in ATTR_FIELDS) for word in raw]]
            if not layouts[0] or any(layout != layouts[0] for layout in layouts[1:]):
                raise ValueError(f"Word occurrences differ for {example_id}")

            ig_scores, rollout_scores = [[word["importance"] for word in attrs] for attrs in saved]
            local_scores = [word.importance for word in local]
            drift = float(np.max(np.abs(np.asarray(local_scores) - rollout_scores)))
            max_drift = max(max_drift, drift)
            if not np.allclose(local_scores, rollout_scores, rtol=1e-4, atol=1e-6):
                raise ValueError(f"Locally recomputed rollout differs for {example_id}: {drift}")

            raw_values = [word.importance for word in raw]
            record = {"example_id": example_id, "word_n": len(raw_values)}
            for ranking, reference in (
                ("signed", ig_scores),
                ("absolute", list(map(abs, ig_scores))),
            ):
                ig_top = set(top_k_indices(reference, 20))
                valid_rank = all(
                    len(set(values)) > 1 for values in (reference, raw_values, rollout_scores)
                )
                for name, values in (("raw", raw_values), ("rollout", rollout_scores)):
                    top = set(top_k_indices(values, 20))
                    record[f"{ranking}_jaccard_{name}"] = len(top & ig_top) / len(top | ig_top)
                    record[f"{ranking}_spearman_{name}"] = (
                        float(spearmanr(reference, values).statistic) if valid_rank else None
                    )
            records.append(record)
        if len(records) % 64 == 0 or len(records) == len(cases):
            print(f"{dataset} seed {seed}: {len(records)}/{len(cases)}", flush=True)
    return records, max_drift


def _summarize(records, metric):
    raw, rollout = (
        {
            row["example_id"]: row[f"{metric}_{name}"]
            for row in records
            if row[f"{metric}_{name}"] is not None
        }
        for name in ("raw", "rollout")
    )
    return {
        "raw_mean": float(np.mean(list(raw.values()))),
        "rollout_mean": float(np.mean(list(rollout.values()))),
        "rollout_minus_raw": paired_mean_difference(rollout, raw),
    }


def main():
    """Verify the six comparisons and write their aggregate and per-input results."""
    config = load_config()
    registry = {model["id"]: PROJECT_ROOT / model["path"] for model in config["app"]["models"]}
    output = PROJECT_ROOT / "results"
    torch.set_num_threads(4)
    summary = {
        "device": "cpu",
        "torch": str(torch.__version__),
        "raw_attention": "last-layer mean over heads, native CLS row",
        "rankings": ["signed IG", "absolute IG (sensitivity)"],
        "top_k_percent": 20,
        "runs": [],
    }
    details = []
    for dataset in DATASETS:
        cohort = Path(config["paths"]["data_processed"]) / "xai/full_v1" / dataset
        _, shared, _ = load_explain_subsets(cohort)
        if len(shared) != 250 or not shared["example_id"].is_unique:
            raise ValueError(f"Expected 250 distinct common test inputs for {dataset}")
        cases = list(shared.itertuples(index=False))
        cohort_files = {
            name: fingerprint(cohort / name)
            for name in ("manifest.json", "test_explain.parquet", "test_explain_slow.parquet")
        }
        jobs, archive = _sources(dataset, cohort_files)
        for seed in SEEDS:
            print(f"{dataset} seed {seed}: weryfikacja checkpointu", flush=True)
            model_id = f"distilbert_{dataset}" + (f"_seed{seed}" if seed != 42 else "")
            checkpoint = registry[model_id]
            weights = fingerprint_files(
                sorted(p for p in checkpoint.rglob("*") if p.is_file()), checkpoint
            )
            ig, rollout = (jobs[seed, method] for method in METHODS)
            if any(
                job.definition["parameters"]["checkpoint_files"] != weights
                or job.definition["checkpoint_sha256"] != digest(weights)
                for job in (ig, rollout)
            ):
                raise ValueError(f"Checkpoint differs from publication for {model_id}")
            model = TransformerPredictProba.load(checkpoint, device=torch.device("cpu"))
            records, drift = _compare(model, cases, ig, rollout, dataset, seed)
            del model
            details.extend(dict(row, dataset=dataset, training_seed=seed) for row in records)
            summary["runs"].append(
                {
                    "dataset": dataset,
                    "training_seed": seed,
                    "input_n": len(records),
                    "checkpoint_sha256": digest(weights),
                    "cohort_files": cohort_files,
                    "archive_manifest": archive,
                    "ig_experiment_id": ig.definition["experiment_id"],
                    "rollout_experiment_id": rollout.definition["experiment_id"],
                    "rollout_recompute_max_abs_difference": drift,
                    "metrics": {
                        f"{rank}_{metric}": _summarize(records, f"{rank}_{metric}")
                        for rank in ("signed", "absolute")
                        for metric in ("spearman", "jaccard")
                    },
                }
            )
    detail_path = output / "large/attention_agreement/examples.jsonl"
    detail_path.parent.mkdir(parents=True, exist_ok=True)
    detail_path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in details))
    summary["details"] = fingerprint(detail_path)
    (output / "attention_agreement.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
