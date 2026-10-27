"""The Colab notebook has executable cells and dataset-specific downloads."""

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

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
