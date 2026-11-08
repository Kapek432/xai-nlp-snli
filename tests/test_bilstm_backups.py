"""Real training survives different roots without repeating completed jobs."""

import copy
import hashlib
import json
import shutil

import pytest

import neural.bilstm_experiments as experiments
from common.runs import fingerprint_files
from neural.bilstm_backups import TrainingBackups
from tests.test_bilstm_experiments import prepare, source_for
from tests.test_bilstm_experiments import setup_run as setup_run


def input_bundle(root):
    files = fingerprint_files([p for p in root.rglob("*") if p.is_file()], root)
    return {
        "bundle_id": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "files": files,
    }


def new_vm(root, bundle, destination):
    for name in bundle["files"]:
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, path)
    return destination


def arguments(config, root, source):
    value = copy.deepcopy(config)
    value["paths"] = {"results": str(root / "results"), "data_processed": str(root / "data")}
    return dict(
        config=value,
        dataset_id="sst2",
        embedding="fasttext",
        source={**source, "path": str(root / "vectors.vec")},
    )


# Existing prepared fixtures use data/<dataset>; the backup protocol accepts any
# bound internal path while artifact paths always live under results/models.
def test_partial_tuning_and_final_replica_resume_across_three_roots(
    setup_run, tmp_path, monkeypatch
):
    config, root = setup_run
    prepare(config, "sst2", include_test=True)
    source = source_for(root, "en")
    bundle = input_bundle(root)
    remote = tmp_path / "outside-vm"
    calls = []
    train = experiments.train_bilstm

    def count(*args, **kwargs):
        calls.append(1)
        return train(*args, **kwargs)

    monkeypatch.setattr(experiments, "train_bilstm", count)
    first = experiments.run_variants(
        **arguments(config, root, source), phase="tune", max_new_trials=1
    )
    assert not first["complete"] and len(calls) == 1
    store = TrainingBackups(remote, bundle)
    assert store.save(root)["completed_jobs"] == 1
    assert store.save(root)["completed_jobs"] == 1
    second = new_vm(root, bundle, tmp_path / "second-vm")
    monkeypatch.setattr(experiments, "PROJECT_ROOT", second)
    restored = TrainingBackups(remote, bundle)
    assert restored.restore(second)["completed_jobs"] == 1
    result = experiments.run_variants(
        **arguments(config, second, source), phase="tune", max_new_trials=1
    )
    assert result["complete"] and len(calls) == 2  # restored trial was not retrained
    assert restored.save(second)["selections"] == 1
    final = experiments.run_variants(**arguments(config, second, source), phase="train", seed=42)
    assert len(calls) == 3
    restored.save(second)
    third = new_vm(root, bundle, tmp_path / "third-vm")
    monkeypatch.setattr(experiments, "PROJECT_ROOT", third)
    latest = TrainingBackups(remote, bundle)
    assert latest.restore(third)["completed_jobs"] == 3
    again = experiments.run_variants(**arguments(config, third, source), phase="train", seed=42)
    assert again == final and len(calls) == 3
    experiments.run_variants(**arguments(config, third, source), phase="train", seed=43)
    assert len(calls) == 4
    assert latest.save(third)["completed_jobs"] == 4
    assert (latest.directory / "previous.json").is_file()
    from zipfile import ZipFile

    for path in (latest.directory / "objects").glob("*.zip"):
        with ZipFile(path) as archive:
            assert sum(name.endswith(".pt") for name in archive.namelist()) <= 1


def test_corrupt_remote_object_and_changed_local_inputs_stop_restore(setup_run, tmp_path):
    config, root = setup_run
    prepare(config, "sst2", include_test=True)
    source = source_for(root, "en")
    bundle = input_bundle(root)
    experiments.run_variants(**arguments(config, root, source), phase="tune", max_new_trials=1)
    store = TrainingBackups(tmp_path / "remote", bundle)
    store.save(root)
    target = new_vm(root, bundle, tmp_path / "next-vm")
    (target / "vectors.vec").write_text("changed")
    with pytest.raises(ValueError, match="input bundle differs"):
        store.restore(target)
    shutil.copy2(root / "vectors.vec", target / "vectors.vec")
    archive = next((store.directory / "objects").glob("*.zip"))
    archive.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        store.restore(target)
    assert not (target / "results/experiments").exists()


def test_stale_writer_cannot_replace_new_head(setup_run, tmp_path):
    config, root = setup_run
    prepare(config, "sst2", include_test=True)
    source = source_for(root, "en")
    bundle = input_bundle(root)
    left, right = [TrainingBackups(tmp_path / "remote", bundle) for _ in range(2)]
    experiments.run_variants(**arguments(config, root, source), phase="tune", max_new_trials=1)
    left.save(root)
    with pytest.raises(ValueError, match="concurrent writers"):
        right.save(root)
