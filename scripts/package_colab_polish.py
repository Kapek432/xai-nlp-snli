"""Export code and prepared Polish splits for a manual Colab GPU run."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def build_bundle(root: Path, output: Path) -> None:
    """Package project sources and prepared Polish datasets for Colab.

    Args:
        root: Project directory containing sources and prepared data.
        output: Destination ZIP archive.

    Raises:
        FileNotFoundError: If either Polish dataset lacks required preparation files.
    """
    sources = []
    for folder in (
        "common",
        "data_io",
        "baselines",
        "neural",
        "scripts",
        "api",
        "configs",
        "tests",
    ):
        sources.extend(
            path for path in (root / folder).rglob("*") if path.suffix in {".py", ".yaml"}
        )
    for filename in ("pyproject.toml", "uv.lock", "README.md"):
        if (root / filename).exists():
            sources.append(root / filename)
    for dataset in ("polemo2", "cdsc_e"):
        directory = root / "data/processed" / dataset
        for filename in ("summary.json", "train.parquet", "val.parquet", "test.parquet"):
            if not (directory / filename).is_file():
                raise FileNotFoundError(
                    f"Prepare {dataset} before exporting: {directory / filename}"
                )
        sources.extend(directory.glob("*.parquet"))
        sources.append(directory / "summary.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(set(sources)):
            archive.write(path, path.relative_to(root).as_posix())


def main() -> None:
    """Parse the output path and export a Polish Colab input bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/large/polish_colab_input.zip"
    )
    args = parser.parse_args()
    build_bundle(ROOT, args.output)
    print(f"Colab input bundle: {args.output}")


if __name__ == "__main__":
    main()
