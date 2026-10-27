"""Research jobs cannot bypass real CUDA evidence, a matched pilot or complete seed matrix."""

import hashlib
import json
import xml.etree.ElementTree as ET

import pytest

from tests.test_colab_xai_bundle import xai_project


def prepared(tmp_path):
    from scripts.package_colab_xai import INPUT_MANIFEST, build_bundle, control_directory

    root = xai_project(tmp_path)
    m = build_bundle(root, tmp_path / "input.zip", "sst2")
    (root / INPUT_MANIFEST).write_text(json.dumps(m))
    directory = control_directory(root, m)
    directory.mkdir(parents=True)
    return root, m, directory


def synthetic_check(root, m, directory):
    # Unit fixture for the gate schema, not evidence of CUDA execution.
    from eval.explanation_store import digest
    from eval.xai_colab import GPU_FLAGS, GPU_TESTS

    xml = ET.Element("testsuites")
    suite = ET.SubElement(xml, "testsuite")
    for name in GPU_TESTS:
        ET.SubElement(suite, "testcase", name=name)
    path = directory / "cuda_tests.xml"
    ET.ElementTree(xml).write(path)
    runtime = {"device": "cuda", "device_name": "unit-fixture"}
    proof = {
        "status": "passed",
        "input_id": digest(m),
        "implementation": m["implementation"],
        "runtime": runtime,
        "checks": dict.fromkeys(GPU_FLAGS, True),
        "cuda_tests": {
            "path": str(path.relative_to(root)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
    }
    (directory / "gpu_check.json").write_text(json.dumps(proof))
    return runtime


def test_research_requires_cuda_check_then_complete_matched_pilot(tmp_path):
    from scripts.run_colab_xai import require_ready

    root, m, d = prepared(tmp_path)
    runtime = {"device": "cuda", "device_name": "unit-fixture"}
    with pytest.raises(ValueError, match="CUDA"):
        require_ready(root, m, runtime, "fast")
    synthetic_check(root, m, d)
    with pytest.raises(ValueError, match="pilot"):
        require_ready(root, m, runtime, "fast")
    with pytest.raises(ValueError, match="runtime|environment"):
        require_ready(root, m, {"device": "cuda", "device_name": "other"}, "pilot")


def test_completion_never_pools_contexts_or_counts_duplicate_tasks(tmp_path):
    from eval.xai_colab import completion_state
    from eval.xai_plan import plan_jobs

    root, m, d = prepared(tmp_path)
    runtime = synthetic_check(root, m, d)
    entries = [
        {"published": True, "task": t, "definition": {"parameters": {"runtime": runtime}}}
        for t in plan_jobs("sst2", "pilot") + plan_jobs("sst2", "all")
    ]
    assert completion_state(root, m, entries)["complete"]
    assert not completion_state(root, m, entries[:-1] + [entries[0]])["complete"]
    entries[-1]["definition"]["parameters"]["runtime"] = {"device": "cuda", "device_name": "other"}
    assert completion_state(root, m, entries)["completed_research_jobs"] == 38
    assert not completion_state(root, m, entries)["complete"]
