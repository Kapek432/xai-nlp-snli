"""Controller restores a different VM and stops computation on backup failure."""

import json

import pytest
import yaml

import neural.bilstm_experiments as experiments
from common.archives import extract_verified
from neural.bilstm_bundle import MANIFEST, build_input
from scripts.run_colab_bilstm_training import run_training
from tests.test_bilstm_bundle import source_project as source_project


def tiny_input(source_project, tmp_path):
    path = source_project / "configs/bilstm_variants.yaml"
    config = yaml.safe_load(path.read_text())
    config["experiment_protocol"]["training_seeds"] = [42]
    settings = config["bilstm_variants"]
    settings.update(tuning_epochs=1, tuning_patience=1, final_epochs=1, final_patience=1)
    settings["defaults"].update(hidden_size=2, dropout=0, batch_size=2)
    settings["grid"] = {"hidden_size": [2], "lr": [0.01, 0.02], "dropout": [0], "batch_size": [2]}
    path.write_text(yaml.safe_dump(config))
    output = tmp_path / "input.zip"
    build_input(source_project, output, ["sst2"])
    root = tmp_path / "vm-one"
    extract_verified(output, MANIFEST, root)
    return output, root


def test_controller_continues_automatically_after_vm_change(source_project, tmp_path, monkeypatch):
    archive, root = tiny_input(source_project, tmp_path)
    remote = tmp_path / "persistent"
    monkeypatch.setattr(experiments, "PROJECT_ROOT", root)
    calls = []
    actual_train = experiments.train_bilstm

    def train(*args, **kwargs):
        calls.append(1)
        return actual_train(*args, **kwargs)

    monkeypatch.setattr(experiments, "train_bilstm", train)
    first = run_training(root, remote, device="cpu", max_new_jobs=1)
    assert first["complete"] is False and first["completed_jobs"] == 1
    next_vm = tmp_path / "vm-two"
    extract_verified(archive, MANIFEST, next_vm)
    monkeypatch.setattr(experiments, "PROJECT_ROOT", next_vm)
    completed = run_training(next_vm, remote, device="cpu")
    assert completed["complete"] is True
    assert completed["completed_jobs"] == 9 and completed["selections"] == 3
    assert len(calls) == 9  # 3 embeddings * (2 tuning trials + one replica), no repeated trial.
    head = json.loads((remote / completed["bundle_id"] / "latest.json").read_text())
    assert all(
        entry.get("runtime", {}).get("device", "cpu") == "cpu" for entry in head["objects"].values()
    )


def test_backup_error_stops_before_next_training_job(source_project, tmp_path, monkeypatch):
    from neural.bilstm_backups import TrainingBackups

    _, root = tiny_input(source_project, tmp_path)
    monkeypatch.setattr(experiments, "PROJECT_ROOT", root)
    calls = []
    train = experiments.train_bilstm

    def counted(*args, **kwargs):
        calls.append(1)
        return train(*args, **kwargs)

    monkeypatch.setattr(experiments, "train_bilstm", counted)
    actual_save = TrainingBackups.save

    def failing_save(self, folder):
        if calls:
            raise OSError("simulated persistent storage failure")
        return actual_save(self, folder)

    monkeypatch.setattr(TrainingBackups, "save", failing_save)
    with pytest.raises(OSError, match="storage failure"):
        run_training(root, tmp_path / "persistent", device="cpu")
    assert len(calls) == 1
