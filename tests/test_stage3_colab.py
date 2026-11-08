"""Stage 3 GPU bundles contain exact sources/checkpoints and export verified results."""

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.package_colab_stage3 import build_bundle, export_results


def make_project(root):
    paths = {
        "common/interface.py": "# interfaces",
        "neural/bilstm.py": "# model",
        "explain/ig.py": "# IG",
        "eval/faithfulness.py": "# metrics",
        "tests/test_ig.py": "# test",
        "configs/config.yaml": "seed: 42",
        "pyproject.toml": "[project]",
        "uv.lock": "# lock",
        "README.md": "# Project",
        ".env": "secret",
        "data/processed/secret.parquet": "data",
        "models/other.bin": "not selected",
    }
    for dataset in ["sst2", "snli", "polemo2", "cdsc_e"]:
        paths[f"models/bilstm/{dataset}.pt"] = f"checkpoint-{dataset}"
    for name, content in paths.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def test_bundle_has_xai_code_all_checkpoints_and_file_fingerprints(tmp_path):
    root = tmp_path / "project"
    make_project(root)
    bundle = tmp_path / "bundle.zip"
    build_bundle(root, bundle)
    with ZipFile(bundle) as archive:
        names = archive.namelist()
        assert "explain/ig.py" in names and "eval/faithfulness.py" in names
        assert all(f"models/bilstm/{d}.pt" in names for d in ["sst2", "snli", "polemo2", "cdsc_e"])
        assert ".env" not in names and "models/other.bin" not in names
        assert not any(name.startswith("data/") for name in names)
        manifest = json.loads(archive.read("stage3_bundle_manifest.json"))
        assert set(manifest["files"]) == set(names) - {"stage3_bundle_manifest.json"}
        import hashlib

        assert manifest["files"]["explain/ig.py"]["sha256"] == hashlib.sha256(b"# IG").hexdigest()


def test_missing_checkpoint_does_not_create_a_partial_bundle(tmp_path):
    root = tmp_path / "project"
    make_project(root)
    (root / "models/bilstm/snli.pt").unlink()
    bundle = tmp_path / "bundle.zip"
    with pytest.raises(FileNotFoundError):
        build_bundle(root, bundle)
    assert not bundle.exists()


def test_symlink_source_is_rejected(tmp_path):
    root = tmp_path / "project"
    make_project(root)
    (root / "common/private.py").symlink_to(root / ".env")
    with pytest.raises(ValueError, match="symlink"):
        build_bundle(root, tmp_path / "bundle.zip")


def make_gpu_results(root, *, skipped=False, device="cuda", status="completed"):
    directory = root / "results/gpu_checks"
    directory.mkdir(parents=True)
    report = {
        "run_id": "gpu-run",
        "device": device,
        "compare_cpu": True,
        "models": {
            dataset: {"records": [{"max_cpu_gpu_difference": 0, "cpu_reference": {}}]}
            for dataset in ["sst2", "snli", "polemo2", "cdsc_e"]
        },
    }
    (directory / "ig_verification_cuda.json").write_text(json.dumps(report))
    (directory / "figures").mkdir()
    (directory / "figures/ig_completeness_cuda.png").write_bytes(b"figure")
    manifest = {
        "run_id": "gpu-run",
        "status": status,
        "kind": "ig_verification_cuda",
        "outputs": {},
    }
    (directory / "cuda_tests.xml").write_text(
        '<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0">'
        '<testcase name="test_cuda_eval_backward_without_enabling_dropout">'
        + ("<skipped/>" if skipped else "")
        + "</testcase></testsuite></testsuites>"
    )
    run = directory / "runs/gpu-run"
    run.mkdir(parents=True)
    for name, source in [
        ("ig_verification_cuda.json", directory / "ig_verification_cuda.json"),
        ("ig_completeness_cuda.png", directory / "figures/ig_completeness_cuda.png"),
    ]:
        payload = source.read_bytes()
        (run / name).write_bytes(payload)
        manifest["outputs"][name] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size": len(payload),
        }
    snapshot = run / "source/explain/ig.py"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"# original source")
    manifest["source_fingerprints"] = {
        "explain/ig.py": {
            "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
            "size": snapshot.stat().st_size,
        }
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
    (directory / "ig_verification_cuda_run.json").write_text(json.dumps(manifest))
    (root / "models").mkdir(exist_ok=True)
    (root / "models/secret.pt").write_bytes(b"do not export")


def test_export_contains_gpu_artifacts_not_checkpoints_or_cpu_results(tmp_path):
    root = tmp_path / "project"
    make_gpu_results(root)
    (root / "results/ig_verification.json").write_text("CPU")
    output = tmp_path / "output.zip"
    export_results(root, output)
    with ZipFile(output) as archive:
        names = archive.namelist()
        assert "results/gpu_checks/cuda_tests.xml" in names
        assert "results/gpu_checks/runs/gpu-run/manifest.json" in names
        assert not any(name.startswith("models/") for name in names)
        assert "results/ig_verification.json" not in names
        assert "stage3_gpu_output_manifest.json" in names


@pytest.mark.parametrize("options", [{"skipped": True}, {"device": "cpu"}, {"status": "failed"}])
def test_export_refuses_skipped_cuda_or_incomplete_run(tmp_path, options):
    root = tmp_path / "project"
    make_gpu_results(root, **options)
    with pytest.raises(ValueError):
        export_results(root, tmp_path / "output.zip")
    assert not (tmp_path / "output.zip").exists()


@pytest.mark.parametrize(
    "change", ["missing_model", "no_cpu_comparison", "tampered_report", "tampered_history"]
)
def test_export_refuses_incomplete_or_modified_evidence(tmp_path, change):
    root = tmp_path / "project"
    make_gpu_results(root)
    directory = root / "results/gpu_checks"
    path = directory / "ig_verification_cuda.json"
    report = json.loads(path.read_text())
    if change == "missing_model":
        report["models"].pop("sst2")
    elif change == "no_cpu_comparison":
        report["compare_cpu"] = False
    elif change == "tampered_history":
        history = directory / "runs/gpu-run/manifest.json"
        value = json.loads(history.read_text())
        value["unexpected"] = "changed"
        history.write_text(json.dumps(value))
    else:
        report["unexpected"] = "changed"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        export_results(root, tmp_path / "out.zip")


def test_stage3_notebook_has_valid_python_and_explicit_cuda_check():
    path = Path("notebooks/04_colab_stage3_gpu.ipynb")
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4
    code = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            ast.parse(source)
            assert cell["outputs"] == [] and cell["execution_count"] is None
            code.append(source)
    combined = "\n".join(code)
    assert "torch.cuda.is_available()" in combined
    assert "--device" in combined and "cuda" in combined
    assert "--compare-cpu" in combined and "--junitxml" in combined
    assert "--export" in combined


def test_local_test_helpers_are_not_shadowed_by_installed_tests_package(tmp_path):
    foreign = tmp_path / "foreign/tests"
    foreign.mkdir(parents=True)
    (foreign / "__init__.py").write_text("# unrelated installed package")
    result = subprocess.run(
        [sys.executable, "-c", "from tests.test_gradient_adapter import wrapper_for"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYTHONPATH": str(foreign.parent)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("change", ["modified_source", "missing_source", "unrecorded_file"])
def test_export_refuses_corrupted_or_incomplete_source_history(tmp_path, change):
    root = tmp_path / "project"
    make_gpu_results(root)
    source = root / "results/gpu_checks/runs/gpu-run/source/explain/ig.py"
    if change == "modified_source":
        source.write_bytes(b"# changed source")
    elif change == "missing_source":
        source.unlink()
    else:
        source.with_name("unexpected.py").write_bytes(b"# extra")
    with pytest.raises(ValueError):
        export_results(root, tmp_path / "output.zip")
