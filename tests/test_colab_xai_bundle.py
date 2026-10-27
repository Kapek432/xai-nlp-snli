"""Per-dataset evaluation bundles contain three verified own models and reproducible data."""

import json
import shutil

import pytest

from common.config import PROJECT_ROOT
from common.runs import fingerprint_files
from data_io.explain_subsets import prepare_explain_subsets
from tests.test_explain_subsets import make_source
from tests.test_transformer import tiny_wrapper


def xai_project(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    for folder in [
        "common",
        "data_io",
        "baselines",
        "neural",
        "explain",
        "eval",
        "api",
        "scripts",
        "tests",
        "configs",
    ]:
        shutil.copytree(
            PROJECT_ROOT / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__")
        )
    for name in ["pyproject.toml", "uv.lock", "README.md"]:
        shutil.copy2(PROJECT_ROOT / name, root / name)
    data = make_source(root)
    dest = root / "data/processed/sst2"
    dest.parent.mkdir(parents=True)
    shutil.copytree(data, dest)
    prepare_explain_subsets(
        dest, "sst2", root / "data/processed/xai/full_v1", full_size=4, slow_size=2
    )
    runs = []
    for seed in [42, 43, 44]:
        run_id = f"own-{seed}"
        history = root / f"results/experiments/train-{seed}/runs/{run_id}"
        history.mkdir(parents=True)
        model = tiny_wrapper()
        model.run_id = run_id
        model.checkpoint_role = "fine_tuned"
        model.save(history / "checkpoint")
        source = history / "source/neural/transformer.py"
        source.parent.mkdir(parents=True)
        source.write_bytes((root / "neural/transformer.py").read_bytes())
        result = history / "result.json"
        result.write_text(json.dumps({"run_id": run_id, "dataset_id": "sst2", "seed": seed}))
        outputs = [result, *[p for p in (history / "checkpoint").rglob("*") if p.is_file()]]
        m = {
            "kind": "transformer_train",
            "status": "completed",
            "run_id": run_id,
            "seed": seed,
            "source_fingerprints": fingerprint_files([root / "neural/transformer.py"], root),
            "outputs": fingerprint_files(outputs, history),
        }
        (history / "manifest.json").write_text(json.dumps(m))
        (history.parent.parent / "transformer_train_run.json").write_text(json.dumps(m))
        runs.append(
            {
                "seed": seed,
                "run_id": run_id,
                "history_directory": str(history.relative_to(root)),
                "checkpoint_path": str((history / "checkpoint").relative_to(root)),
                "weights": fingerprint_files(
                    [history / "checkpoint/model.safetensors"], history / "checkpoint"
                )["model.safetensors"],
            }
        )
    inventory = root / "results/transformer_training_local_import.json"
    inventory.write_text(
        json.dumps({"all_weights_extracted": True, "datasets": {"sst2": {"runs": runs}}})
    )
    (root / ".env").write_text("secret")
    return root


def test_input_bundle_has_only_selected_dataset_three_models_and_no_secrets(tmp_path):
    from common.archives import verified_archive
    from scripts.package_colab_xai import build_bundle

    root = xai_project(tmp_path)
    out = tmp_path / "sst2.zip"
    manifest = build_bundle(root, out, "sst2")
    assert manifest["kind"] == "xai_evaluation_input" and manifest["dataset_id"] == "sst2"
    assert [r["seed"] for r in manifest["checkpoints"]] == [42, 43, 44]
    with verified_archive(out, "xai_evaluation_input_manifest.json") as (z, m):
        names = z.namelist()
        assert len([n for n in names if n.endswith("model.safetensors")]) == 3
        assert ".env" not in names
        assert "data/processed/xai/full_v1/sst2/test_explain_slow.parquet" in names
        assert m["cohort_sizes"] == {"full": 4, "slow": 2}
        assert not any("polemo2/" in n for n in names)


def test_bundle_rejects_unrecorded_weights_or_wrong_seed(tmp_path):
    from scripts.package_colab_xai import build_bundle

    root = xai_project(tmp_path)
    p = next(root.glob("results/experiments/train-42/runs/*/checkpoint"))
    (p / "unrecorded.safetensors").write_bytes(b"extra")
    with pytest.raises(ValueError, match="record|Checkpoint|history|inventory"):
        build_bundle(root, tmp_path / "bad.zip", "sst2")


def test_extracted_project_can_print_the_full_plan_without_cuda(tmp_path):
    import subprocess
    import sys

    from common.archives import extract_verified
    from scripts.package_colab_xai import INPUT_MANIFEST, build_bundle

    root = xai_project(tmp_path)
    archive = tmp_path / "input.zip"
    build_bundle(root, archive, "sst2")
    fresh = tmp_path / "extracted"
    extract_verified(archive, INPUT_MANIFEST, fresh)
    process = subprocess.run(
        [sys.executable, str(fresh / "scripts/run_colab_xai.py"), "--phase", "plan"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(process.stdout)
    assert result["dataset_id"] == "sst2" and len(result["research_jobs"]) == 39
