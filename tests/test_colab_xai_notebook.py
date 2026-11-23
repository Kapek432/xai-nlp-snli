"""The Colab notebook has executable cells and dataset-specific downloads."""

import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.config import PROJECT_ROOT


def test_notebook_code_parses_and_export_cells_use_the_selected_dataset(tmp_path):
    path = PROJECT_ROOT / "notebooks/06_colab_evaluate_xai.ipynb"
    assert path.exists()
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4
    roles = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            ast.parse(source)
            if "xai_role" in cell.get("metadata", {}):
                roles[cell["metadata"]["xai_role"]] = source
    downloads = []
    commands = []

    def run(command, check):
        assert check is True
        commands.append(command)
        target = Path(command[command.index("--output") + 1])
        target.write_bytes(b"fixture-export")

    scope = {
        "DATASET": "snli",
        "CONTENT": tmp_path,
        "sys": sys,
        "Path": Path,
        "subprocess": SimpleNamespace(run=run),
        "files": SimpleNamespace(download=lambda p: downloads.append(p)),
    }
    exec(roles["export_partial"], scope)
    exec(roles["export_full"], scope)
    assert downloads == [
        str(tmp_path / "snli_xai_progress.zip"),
        str(tmp_path / "snli_xai_outputs.zip"),
    ]
    assert "--allow-partial" in commands[0] and "--allow-partial" not in commands[1]


@pytest.mark.parametrize("existing", [False, True])
def test_cuda_check_cell_prepares_proof_directory_on_first_run_and_retry(tmp_path, existing):
    from common.runs import _write_json

    notebook = json.loads((PROJECT_ROOT / "notebooks/06_colab_evaluate_xai.ipynb").read_text())
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("metadata", {}).get("xai_role") == "cuda_check"
    )
    from eval.explanation_store import digest

    manifest = {"dataset_id": "sst2", "fixture": True}
    control = tmp_path / "results/xai_colab/sst2" / digest(manifest)
    if existing:
        control.mkdir(parents=True)

    # The immutable bundled runner writes atomically and requires this parent.
    def run_phase(phase):
        assert phase == "check"
        _write_json(control / "checks/proof.json", {"fixture": True})

    for _ in range(2):
        exec(
            source,
            {
                "PROJECT": tmp_path,
                "run_phase": run_phase,
                "INPUT_MANIFEST": manifest,
                "hashlib": hashlib,
                "json": json,
            },
        )
        assert json.loads((control / "checks/proof.json").read_text()) == {"fixture": True}


def test_notebook_runs_whole_fast_and_slow_phases_by_default(tmp_path):
    notebook = json.loads((PROJECT_ROOT / "notebooks/06_colab_evaluate_xai.ipynb").read_text())
    source = next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and "def run_phase(" in "".join(cell["source"])
    )
    commands = []

    def popen(command, start_new_session):
        assert start_new_session
        commands.append(command)
        return SimpleNamespace(wait=lambda: 0)

    scope = {
        "sys": sys,
        "PROJECT": tmp_path,
        "subprocess": SimpleNamespace(Popen=popen),
    }
    exec(source, scope)
    scope["run_phase"]("fast", capped=True)
    scope["run_phase"]("slow", capped=True)
    assert [command[command.index("--phase") + 1] for command in commands] == [
        "plan",
        "fast",
        "slow",
    ]
    assert all("--max-new-jobs" not in command for command in commands)
