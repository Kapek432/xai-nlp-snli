"""Exercise the preparation CLI through real adapters and filesystem output."""

import pytest

from data_io import polemo2
from scripts.prepare_polish_data import main


def test_cli_prepares_only_selected_dataset(monkeypatch, tmp_path):
    labels = [
        "__label__meta_minus_m",
        "__label__meta_plus_m",
        "__label__meta_zero",
        "__label__meta_amb",
    ]
    dataset = {
        split: {"sentence": [f"{split} opinia {i}" for i in range(4)], "target": labels}
        for split in ("train", "validation", "test")
    }
    monkeypatch.setattr(polemo2, "load_dataset", lambda *a, **k: dataset)
    main(["--dataset", "polemo2", "--revision", "a" * 40, "--output", str(tmp_path)])
    assert (tmp_path / "polemo2" / "summary.json").exists()
    assert not (tmp_path / "snli").exists()
    assert not (tmp_path / "sst2").exists()


def test_cdsc_cli_requires_direction_before_any_download(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        main(["--dataset", "cdsc_e", "--revision", "b" * 40, "--output", str(tmp_path)])
    assert not (tmp_path / "cdsc_e").exists()
