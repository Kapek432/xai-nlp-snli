"""The exported Colab input includes source and prepared data, never local secrets."""

from zipfile import ZipFile

from scripts.package_colab_polish import build_bundle


def test_bundle_includes_only_explicit_project_inputs(tmp_path):
    root = tmp_path / "project"
    for folder in ("configs", "common", "data/processed/polemo2", "data/processed/cdsc_e"):
        (root / folder).mkdir(parents=True)
    (root / "configs/config.yaml").write_text("seed: 42")
    (root / "common/tasks.py").write_text("# dataset catalog")
    (root / ".env").write_text("secret")
    for dataset in ("polemo2", "cdsc_e"):
        (root / f"data/processed/{dataset}/summary.json").write_text("{}")
        for split in ("train", "val", "test"):
            (root / f"data/processed/{dataset}/{split}.parquet").write_bytes(b"input")
    output = tmp_path / "bundle.zip"
    build_bundle(root, output)
    with ZipFile(output) as archive:
        names = archive.namelist()
        assert "common/tasks.py" in names
        assert "data/processed/polemo2/train.parquet" in names
        assert "data/processed/cdsc_e/summary.json" in names
        assert ".env" not in names
        assert all(not name.startswith(("/", "../")) for name in names)
