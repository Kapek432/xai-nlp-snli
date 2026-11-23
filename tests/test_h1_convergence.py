"""Convergence-controlled ablations keep targets and pair only accepted IDs."""

from eval.h1_convergence import converged_explanation, paired_conditions
from tests.test_ig import AnalyticalModel


def test_linear_ig_converges_with_fixed_target_and_saves_vectors():
    result = converged_explanation(
        AnalyticalModel(), "2 3", target=1, options={}, steps=(4, 8), batch_size=1
    )
    assert result["accepted"]
    assert result["explanation"]["metadata"]["target_index"] == 1
    assert len(result["trace"][0]["word_scores"]) == 2
    assert result["trace"][-1]["assessment"]["accepted"]


def test_common_acceptance_not_position_drives_pairing():
    left = {"a": {"accepted": True}, "b": {"accepted": False}}
    right = {"b": {"accepted": True}, "a": {"accepted": True}}
    assert paired_conditions(left, right) == ["a"]


def test_summary_rejects_shortened_ladder_even_with_valid_checksums(tmp_path, monkeypatch):
    import json
    from copy import deepcopy

    import pytest

    from eval.explanation_store import digest
    from eval.h1_convergence import CONDITIONS
    from eval.transformer_ig_audit import PROTOCOL
    from scripts import summarize_h1_convergence as module
    from scripts.package_h1_convergence import INPUT_DIR

    monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    reference = {"cases": [{"id": "a"}]}
    target = tmp_path / INPUT_DIR / "sst2.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(reference))
    identity = {
        "dataset": "sst2",
        "reference_sha256": digest(reference),
        "protocol": PROTOCOL,
        "conditions": CONDITIONS,
        "max_steps": 64,
        "limit": 1,
    }
    binding = digest(identity)
    progress = tmp_path / "progress"
    progress.mkdir()
    result = converged_explanation(
        AnalyticalModel(), "1 2", target=0, options={}, steps=(32, 64), batch_size=1
    )
    result = deepcopy(result)
    result["trace"][0]["steps"] = 16
    payload = {
        "binding": binding,
        "example_id": "a",
        "condition": "reference",
        "settings": {},
        **result,
    }
    (progress / "record.json").write_text(
        json.dumps({"payload": payload, "sha256": digest(payload)})
    )
    (progress / "completed.json").write_text(
        json.dumps(
            {
                "identity": identity,
                "binding": binding,
                "complete": True,
                "full_protocol": False,
                "records": [{"file": "record.json", "example_id": "a", "condition": "reference"}],
            }
        )
    )
    with pytest.raises(ValueError, match="ladder mismatch"):
        module.summarize(progress, tmp_path / "out.json", allow_partial=True)
