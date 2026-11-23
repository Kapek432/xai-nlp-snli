"""Restore UI assets into their configured locations in this project checkout."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.ui_assets import import_assets


def main() -> None:
    """Import a verified asset ZIP, optionally replacing different existing files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="ZIP received from the project's author")
    parser.add_argument("--replace", action="store_true", help="Replace differing asset files")
    args = parser.parse_args()
    try:
        result = import_assets(ROOT, args.archive, replace=args.replace)
        print(
            f"Done. Models: {result['models']}, files: {result['files']}, "
            f"written: {result['written']}."
        )
        print("Start the backend and frontend as described in README.md.")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Import failed: {error}\n")


if __name__ == "__main__":
    main()
