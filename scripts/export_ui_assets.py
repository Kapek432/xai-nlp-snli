"""Package all models, metrics, figures and public assets required by the UI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.ui_assets import collect_assets, export_assets


def main() -> None:
    """Export a complete asset ZIP or preview its inventory without writing it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/ui_assets.zip")
    parser.add_argument(
        "--list", action="store_true", help="Show inventory and size without exporting"
    )
    args = parser.parse_args()
    try:
        if args.list:
            layout, sources = collect_assets(ROOT)
            for path in sources:
                print(f"{path.stat().st_size:>12}  {path.relative_to(ROOT)}")
            print(
                f"Modele: {len(layout['models'])}, pliki: {len(sources)}, "
                f"bajty: {sum(p.stat().st_size for p in sources)}"
            )
            return
        manifest = export_assets(ROOT, args.output)
        print(f"Gotowe: {args.output.resolve()} ({len(manifest['files'])} plików)")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Eksport przerwany: {error}\n")


if __name__ == "__main__":
    main()
