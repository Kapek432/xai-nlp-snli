"""Freeze published controls and three checkpoints per dataset for the IG audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from api.settings import load_settings
from common.archives import write_archive
from common.config import PROJECT_ROOT
from common.runs import _write_json, fingerprint_files
from data_io.explain_subsets import load_explain_subsets
from eval.explanation_store import digest
from eval.published_jobs import load_published_job
from scripts.evaluate_transformer_ig_ablations import MODELS
from scripts.package_colab_stage3 import FOLDERS

MANIFEST = "transformer_ig_audit_input_manifest.json"
INPUTS = Path("results/large/transformer_ig_audit_inputs")


def prepare(dataset: str) -> tuple[dict, list[Path]]:
    """Reduce verified historical publications to portable paired comparison inputs."""
    root = PROJECT_ROOT
    cohort = root / "data/processed/xai/full_v1" / dataset
    _, cases, _ = load_explain_subsets(cohort)
    cohort_paths = [
        cohort / n for n in ("manifest.json", "test_explain.parquet", "test_explain_slow.parquet")
    ]
    cohort_hashes = fingerprint_files(cohort_paths, cohort)
    proof_path = root / f"results/{dataset}_xai_import_verification.json"
    proof = json.loads(proof_path.read_text())
    restored = root / proof.get("restored_root", ".")
    provenance = root / proof["provenance_directory"] if dataset == "sst2" else restored
    archive_path = provenance / "xai_evaluation_output_manifest.json"
    archive = json.loads(archive_path.read_text())
    if not proof["status"]["complete"] or not archive["complete"]:
        raise ValueError("Historical import is incomplete")
    runs = {str(seed): {"jobs": {}} for seed in (42, 43, 44)}
    sources = fingerprint_files([proof_path, archive_path], root)
    selected_ids = set(cases.example_id)
    for job_id in archive["job_ids"]:
        directory = restored / "results/experiments" / job_id
        manifest = directory / "explanation_evaluation_run.json"
        definition = json.loads(manifest.read_text())["experiment"]
        if definition["parameters"]["cost_pilot"]:
            continue
        if definition["parameters"]["cohort_files"] != cohort_hashes:
            raise ValueError("Historical cohort differs")
        for name in ("explanation_evaluation_run.json", "summary.json", "examples.jsonl"):
            path = directory / name
            expected = archive["files"][path.relative_to(restored).as_posix()]
            if fingerprint_files([path], directory)[name] != expected:
                raise ValueError("Historical publication differs from verified archive")
        job = load_published_job(directory, include_attributions=definition["method"] == "ig")
        if not selected_ids.issubset(job.examples):
            raise ValueError("Historical method misses shared cases")
        sources.update(fingerprint_files([manifest, directory / "examples.jsonl"], root))
        run = runs[str(definition["training_seed"])]
        method = definition["method"]
        key = method + (f":{definition['method_seed']}" if definition["method_seed"] else "")
        if key in run["jobs"]:
            raise ValueError("Duplicate historical condition")
        run["jobs"][key] = {
            "experiment_id": job_id,
            "checkpoint_sha256": definition["checkpoint_sha256"],
            "scores": [
                dict(
                    removal=r,
                    k_percent=k,
                    metric=m,
                    values={i: v for i, v in values.items() if i in selected_ids},
                )
                for (r, k, m), values in job.scores.items()
            ],
        }
        if method == "ig":
            run["examples"] = {i: job.examples[i] for i in selected_ids}
            run["historical_ig_metadata"] = {
                row["example_id"]: row["explanation"]["metadata"]
                for row in map(json.loads, (directory / "examples.jsonl").read_text().splitlines())
                if row["example_id"] in selected_ids
            }
    paths = list(cohort_paths)
    settings = load_settings()
    for seed, run in runs.items():
        model_id = MODELS[dataset] + (f"_seed{seed}" if seed != "42" else "")
        checkpoint = settings.models[model_id].path
        checkpoint_paths = sorted(p for p in checkpoint.rglob("*") if p.is_file())
        weights = fingerprint_files(checkpoint_paths, checkpoint)
        if len(run["jobs"]) != 13 or any(
            job["checkpoint_sha256"] != digest(weights) for job in run["jobs"].values()
        ):
            raise ValueError("Incomplete method matrix or checkpoint mismatch")
        for row in cases.itertuples(index=False):
            item = (row.premise, row.hypothesis) if dataset in {"snli", "cdsc_e"} else row.text
            old = run["examples"][row.example_id]
            if old["input_sha256"] != digest(item) or old["label"] != row.label:
                raise ValueError("Historical input or label mismatch")
        run.update(
            model_id=model_id,
            checkpoint=checkpoint.relative_to(root).as_posix(),
            checkpoint_files=weights,
        )
        paths += checkpoint_paths
    payload = {
        "dataset": dataset,
        "cohort": cohort.relative_to(root).as_posix(),
        "cohort_files": cohort_hashes,
        "runs": runs,
        "historical_sources": sources,
    }
    target = root / INPUTS / f"{dataset}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    _write_json(target, payload)
    return payload, paths + [target]


def main() -> None:
    """Prepare reference snapshots and optionally package a complete portable ZIP."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = []
    for dataset in args.dataset:
        _, required = prepare(dataset)
        paths += required
        print(
            f"Prepared {dataset}: 250 inputs, 3 checkpoints, 39 historical conditions", flush=True
        )
    if args.output:
        paths += [
            p
            for folder in FOLDERS
            for p in (PROJECT_ROOT / folder).rglob("*")
            if p.is_file() and p.suffix in {".py", ".yaml"}
        ]
        paths += [PROJECT_ROOT / p for p in ("pyproject.toml", "uv.lock", "README.md")]
        manifest = write_archive(
            PROJECT_ROOT,
            args.output,
            paths,
            MANIFEST,
            {"kind": "transformer_ig_audit_input", "datasets": args.dataset},
        )
        print(
            json.dumps(
                {
                    "archive": str(args.output),
                    "files": len(manifest["files"]),
                    "manifest_sha256": digest(manifest),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
