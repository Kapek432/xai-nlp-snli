"""Static contract for the Google Drive resumable XAI notebook."""

import ast
import json

from common.config import PROJECT_ROOT


def test_drive_notebook_parses_and_checkpoints_each_completed_job():
    """Require a single automatic runner with Drive restore and job boundaries."""
    path = PROJECT_ROOT / "notebooks/09_colab_xai_drive_resume.ipynb"
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4
    roles = {
        cell["metadata"]["xai_role"]: "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code" and "xai_role" in cell.get("metadata", {})
    }
    assert set(roles) == {"configuration", "automatic_runner"}
    for source in roles.values():
        ast.parse(source)
    runner = roles["automatic_runner"]
    assert "--max-new-jobs', '1'" in runner
    assert "scripts/package_colab_xai.py', '--restore'" in runner
    assert "snapshot(project, dataset, complete=state['complete'])" in runner
    assert "run_phase_with_live_progress(command, project=project, dataset=dataset)" in runner
    assert "completed}/{expected} przykładów" in runner
    assert "if state['complete']:\n            return state" in runner
    assert "/ 'checks').mkdir(parents=True, exist_ok=True)" in runner
    assert "Ostatni log: {latest}" in runner
    assert (
        "if initial['runtime'] is not None and initial['runtime'] != current_runtime(project):"
        in runner
    )
