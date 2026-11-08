"""Verify archived Transformer XAI and analyze all conditions on the common 250 inputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.archives import extract_verified, verified_archive
from common.runs import _write_json
from eval.explanation_store import digest
from eval.xai_colab import collect_progress, completion_state
from eval.xai_figure_data import fingerprint, matched_analysis
from eval.xai_plan import plan_jobs, task_key
from scripts.prepare_meeting3_materials import LABELS, plots


def main():
    """Validate immutable evidence and write reproducible statistics and slide plots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--dataset", choices=("polemo2", "snli", "cdsc_e"), default="polemo2")
    args = parser.parse_args()
    archive, dataset = args.archive.resolve(), args.dataset
    archive_info = fingerprint(archive)
    with ZipFile(ROOT / f"results/large/{dataset}_xai_input.zip") as z:
        manifest = json.loads(z.read("xai_evaluation_input_manifest.json"))
    destination = ROOT / f"results/large/{dataset}_xai_verified" / archive_info["sha256"]
    with verified_archive(archive, "xai_evaluation_output_manifest.json") as (_, output):
        if (
            output["dataset_id"] != dataset
            or output["input_id"] != digest(manifest)
            or not output["complete"]
        ):
            raise ValueError("Archive is incomplete or bound to another input")
    print("ZIP inventory and hashes verified; extracting results", flush=True)
    extract_verified(archive, "xai_evaluation_output_manifest.json", destination)
    progress = collect_progress(destination, manifest)
    state = completion_state(destination, manifest, progress)
    if not state["complete"] or any(output.get(k) != v for k, v in state.items()):
        raise ValueError("Archive completion differs from validated publications")
    research = [p for p in progress if not p["task"]["cost_pilot"]]
    if {task_key(p["task"]) for p in research} != {
        task_key(t) for t in plan_jobs(dataset, "all")
    } or len(research) != 39:
        raise ValueError("Research matrix differs from the frozen plan")
    print("39 research publications and 7 pilot jobs verified; bootstrap on common250", flush=True)
    report = matched_analysis([p["published"] for p in research])
    report.update(dataset_id=dataset, archive=archive_info, input_id=digest(manifest))
    target = ROOT / f"results/{dataset}_xai_analysis.json"
    _write_json(target, report)
    chosen = [
        j for j in report["jobs"] if j["training_seed"] == 42 and j["method_seed"] in (None, 101)
    ]
    for removal in ("delete", "mask"):
        curves = [
            (LABELS[j["method"]], [p for p in j["statistics"] if p["removal"] == removal])
            for j in chosen
        ]
        plots(curves, f"{dataset}_{removal}", True)
    proof = {
        "archive": archive.name,
        "archive_fingerprint": archive_info,
        "restored_root": str(destination.relative_to(ROOT)),
        "status": state,
        "common_n": report["common_n"],
        "research_jobs": len(research),
        "analysis": str(target.relative_to(ROOT)),
        "analysis_fingerprint": fingerprint(target),
        "new_model_calls": False,
        "limitations": "Pointwise conditional bootstrap CI; seeds kept separate.",
    }
    _write_json(ROOT / f"results/{dataset}_xai_import_verification.json", proof)
    print(json.dumps(proof, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
