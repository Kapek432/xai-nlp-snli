"""Prepare exact historical H1 test cohorts and seed-42 weights for GPU controls."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from api.settings import load_settings
from common.archives import write_archive
from common.config import PROJECT_ROOT
from common.runs import _write_json, fingerprint_files
from scripts.evaluate_transformer_ig_ablations import MODELS, AblationModel, _mean_embedding
from scripts.package_colab_stage3 import FOLDERS

MANIFEST = "h1_convergence_input_manifest.json"
INPUT_DIR = Path("results/large/h1_convergence_inputs")


def main():
    """Compute train-only reference embeddings and freeze immutable test examples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = PROJECT_ROOT
    paths = []
    torch.set_num_threads(2)
    for dataset, model_id in MODELS.items():
        checkpoint = load_settings().models[model_id].path
        old_path = root / f"results/large/transformer_ig_ablations/test_per_class_8/{dataset}.json"
        old = json.loads(old_path.read_text())
        columns = ["premise", "hypothesis"] if dataset in {"snli", "cdsc_e"} else ["text"]
        data_dir = root / "data/processed" / dataset
        train_path, test_path = data_dir / "train.parquet", data_dir / "test.parquet"
        test = pd.read_parquet(test_path)
        model = AblationModel.load(checkpoint, device=torch.device("cpu"))
        if model.run_id != old["checkpoint_run_id"]:
            raise ValueError("Checkpoint differs from historical H1")
        for path in [train_path, test_path]:
            current = fingerprint_files([path], root)
            if any(old["inputs"].get(k) != v for k, v in current.items()):
                raise ValueError("Historical training/test data changed")
        mean, count = _mean_embedding(model, pd.read_parquet(train_path, columns=columns), columns)
        cases = []
        for example in old["examples"]:
            row = test.loc[int(example["id"].rsplit(":", 1)[1])]
            item = row[columns[0]] if len(columns) == 1 else tuple(row[c] for c in columns)
            if int(row.label) != example["label"]:
                raise ValueError("Historical label changed")
            cases.append({**example, "item": item})
        files = sorted(p for p in checkpoint.rglob("*") if p.is_file())
        if any(old["inputs"].get(k) != v for k, v in fingerprint_files(files, root).items()):
            raise ValueError("Historical checkpoint bytes changed")
        payload = {
            "dataset": dataset,
            "checkpoint": checkpoint.relative_to(root).as_posix(),
            "checkpoint_files": fingerprint_files(files, checkpoint),
            "cases": cases,
            "mean_embedding": mean.cpu().tolist(),
            "training_content_tokens": count,
            "historical": old,
            "input_fingerprints": fingerprint_files([old_path, train_path, test_path], root),
        }
        target = root / INPUT_DIR / f"{dataset}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_json(target, payload)
        paths += files + [target]
        del model
        print(f"{dataset}: frozen {len(cases)} test examples and train-only embedding", flush=True)
    if args.output:
        paths += [
            p
            for folder in FOLDERS
            for p in (root / folder).rglob("*")
            if p.is_file() and p.suffix in {".py", ".yaml"}
        ]
        paths += [root / n for n in ["pyproject.toml", "uv.lock", "README.md"]]
        manifest = write_archive(
            root,
            args.output,
            paths,
            MANIFEST,
            {"kind": "h1_convergence_input", "datasets": list(MODELS)},
        )
        print(json.dumps({"archive": str(args.output), "files": len(manifest["files"])}))


if __name__ == "__main__":
    main()
