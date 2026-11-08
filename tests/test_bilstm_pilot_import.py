"""Checksums alone cannot promote wrong CPU, partial or mismatched CUDA results."""

import json
from pathlib import Path

import pytest

from common.archives import verified_archive, write_archive
from neural.bilstm_bundle import MANIFEST, build_input
from neural.bilstm_pilot_import import OUTPUT_MANIFEST, import_cuda_pilot
from tests.test_bilstm_bundle import source_project as source_project


def make_result(root, input_zip, directory, mutate):
    with verified_archive(input_zip, MANIFEST) as (_, bundle):
        pass
    stage = directory / "output"
    files = []
    for definition in bundle["pilot_jobs"]:
        fields = {
            key: value
            for key, value in bundle["files"].items()
            if key.startswith("neural/")
            and Path(key).stem
            in {
                "bilstm_cuda_pilot",
                "bilstm",
                "attribution",
                "embeddings",
                "encoding",
                "training",
                "tokenizer",
                "vocab",
            }
        }
        for key in (
            "configs/bilstm_variants.yaml",
            "data/processed/sst2/summary.json",
            "data/processed/sst2/train.parquet",
        ):
            fields[key] = bundle["files"][key]
        if definition["embedding"] != "scratch":
            for suffix in ("json", "vec"):
                key = f"resources/embeddings/{definition['embedding']}_en_300.{suffix}"
                fields[key] = bundle["files"][key]
        job = {
            **definition,
            "bundle_id": bundle["bundle_id"],
            "device": "cuda",
            "cuda_validated": True,
            "input_fingerprints": fields,
            "hidden_size": 256,
            "batch_size_requested": 64,
            "batch_size_actual": 2,
            "embed_dim": 300,
            "max_len": 64,
            "seed": 42,
            "retained_lengths": [2, 2],
            "training_step_seconds": [0.1, 0.1, 0.1],
            "xai_backward_seconds": 0.1,
            "gpu_total_memory": 16000000000,
            "gpu_name": "synthetic-test-fixture",
            "cuda_runtime": "fixture",
            "training_peaks": {"allocated_bytes": 100, "reserved_bytes": 200},
            "xai_peaks": {"allocated_bytes": 100, "reserved_bytes": 200},
            "prediction_parity_max_abs": 0,
        }
        mutate(job)
        name = "--".join(definition[k] for k in ("dataset", "architecture", "embedding"))
        path = stage / f"results/bilstm_gpu_pilot/{bundle['bundle_id']}/{name}--cuda.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(job))
        files.append(path)
    output = directory / "result.zip"
    write_archive(
        stage,
        output,
        files,
        OUTPUT_MANIFEST,
        {
            "kind": "bilstm_pilot_output",
            "bundle_id": bundle["bundle_id"],
            "device": "cuda",
            "complete": True,
            "cuda_validated": True,
            "expected_jobs": bundle["pilot_jobs"],
            "completed_jobs": bundle["pilot_jobs"],
        },
    )
    return output


def test_valid_bound_result_imports(source_project, tmp_path):
    archive = tmp_path / "input.zip"
    build_input(source_project, archive, ["sst2"])
    output = make_result(source_project, archive, tmp_path, lambda job: None)
    result = import_cuda_pilot(archive, output, tmp_path / "imported")
    assert result["cuda_validated"] and len(result["jobs"]) == 3
    assert len(list((tmp_path / "imported").rglob("*--cuda.json"))) == 3


@pytest.mark.parametrize("case", ["cpu", "fingerprint", "memory", "timing", "settings"])
def test_semantic_corruption_rejected_after_recomputed_zip_hashes(source_project, tmp_path, case):
    archive = tmp_path / "input.zip"
    build_input(source_project, archive, ["sst2"])

    def mutate(job):
        if case == "cpu":
            job["device"] = "cpu"
        elif case == "fingerprint":
            job["input_fingerprints"]["neural/bilstm.py"] = {"size": 1, "sha256": "0" * 64}
        elif case == "memory":
            job["training_peaks"]["allocated_bytes"] = 999999999999
        elif case == "timing":
            job["training_step_seconds"][0] = -1
        else:
            job["hidden_size"] = 128

    output = make_result(source_project, archive, tmp_path, mutate)
    with pytest.raises(ValueError):
        import_cuda_pilot(archive, output, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
