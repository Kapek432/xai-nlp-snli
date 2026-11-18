"""Reproduce the isolated historical/GPU top-10 discrepancy on the same CPU model."""

import json
from pathlib import Path

import torch

from common.config import PROJECT_ROOT
from common.perturbations import top_k_indices
from common.runs import _write_json, fingerprint_files
from eval.explanation_store import digest
from explain.ig import explain_ig
from scripts.evaluate_transformer_ig_ablations import AblationModel


def main():
    """Record the observed near-tie instead of attributing it to integration convergence."""
    root = PROJECT_ROOT
    refpath = root / "results/large/h1_convergence_inputs/polemo2.json"
    ref = json.loads(refpath.read_text())
    case = next(c for c in ref["cases"] if c["id"] == "polemo2:test:469")
    folder = root / "results/large/h1_convergence_received/20261118/full/polemo2"
    paths = list(folder.glob("*/completed.json"))
    if len(paths) != 1:
        raise ValueError("Expected one completed PolEmo2 context")
    completed = json.loads(paths[0].read_text())
    if (
        digest(completed["identity"]) != completed["binding"]
        or digest(ref) != completed["identity"]["reference_sha256"]
    ):
        raise ValueError("Unexpected result identity")
    entry = next(
        e
        for e in completed["records"]
        if e["example_id"] == case["id"] and e["condition"] == "embedding_reduction:signed_max"
    )
    path = paths[0].parent / entry["file"]
    record = json.loads(path.read_text())
    if digest(record["payload"]) != record["sha256"]:
        raise ValueError("Unexpected record checksum")
    gpu = record["payload"]["fixed50_explanation"]
    checkpoint = root / ref["checkpoint"]
    files = [checkpoint / n for n in ref["checkpoint_files"]]
    if fingerprint_files(files, checkpoint) != ref["checkpoint_files"]:
        raise ValueError("Checkpoint changed")
    torch.set_num_threads(2)
    model = AblationModel.load(checkpoint, device=torch.device("cpu"))
    cpu = explain_ig(
        model,
        [case["item"]],
        task="polemo2",
        target=case["target"],
        n_steps=50,
        embedding_reduction="signed_max",
        integration_batch_size=8,
    )[0]

    def layout(attrs):
        """Compare word occurrences independently of their numeric scores."""
        return [(a["word"], a["segment"], a["start"], a["end"]) for a in attrs]

    from dataclasses import asdict

    if layout([asdict(a) for a in cpu.attributions]) != layout(gpu["attributions"]):
        raise ValueError("Word layout changed")
    old = next(
        row
        for row in ref["historical"]["records"]["embedding_reduction:signed_max"]["metrics"]
        if row["example_id"] == case["id"] and row["removal"] == "delete" and row["k_percent"] == 10
    )
    cpu_scores = cpu.importances()
    gpu_scores = [a["importance"] for a in gpu["attributions"]]
    result = {
        "example_id": case["id"],
        "target": case["target"],
        "condition": "embedding_reduction:signed_max",
        "steps": 50,
        "historical_top10": old["selected_indices"],
        "cpu_top10": top_k_indices(cpu_scores, 10),
        "gpu_top10": top_k_indices(gpu_scores, 10),
        "boundary_cpu_scores": {str(i): cpu_scores[i] for i in [63, 83]},
        "boundary_gpu_scores": {str(i): gpu_scores[i] for i in [63, 83]},
        "cpu_matches_historical": top_k_indices(cpu_scores, 10) == old["selected_indices"],
        "top20_sets_equal": set(top_k_indices(cpu_scores, 20))
        == set(top_k_indices(gpu_scores, 20)),
        "inputs": fingerprint_files([refpath, path, Path(__file__).resolve()], root),
    }
    _write_json(root / "results/h1_rounding_diagnostic.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}, indent=2))


if __name__ == "__main__":
    main()
