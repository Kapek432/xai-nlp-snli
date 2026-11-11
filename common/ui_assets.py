"""Collect and restore the runtime assets referenced by the web application."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath

import yaml

from api.settings import METRIC_FILES
from common.archives import _fingerprint, verified_archive, write_archive

MANIFEST = "ui_assets_manifest.json"
PUBLIC_SUFFIXES = {".json", ".svg", ".png", ".jpg", ".jpeg", ".webp", ".ico", ".woff2"}
MODEL_SUFFIXES = {".json", ".txt", ".model", ".safetensors", ".bin", ".pt", ".pth", ".joblib"}
WEB_EXPORTS = (
    "xai-faithfulness.json",
    "xai-premise-artifacts.json",
    "xai-esnli-agreement.json",
    "xai-ig-ablations.json",
)


def _project_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value or str(path) != value:
        raise ValueError(f"Path must be relative to the project: {value}")
    if not path.parts or path.parts[0] not in {"models", "results"}:
        raise ValueError(f"Unsupported asset path: {value}")
    return value


def catalog(root: Path) -> dict:
    """Read portable asset locations from the receiving project's configuration."""
    config = yaml.safe_load((root / "configs/config.yaml").read_text(encoding="utf-8"))
    app = config["app"]
    return {
        "models": [
            {"id": model["id"], "family": model["family"], "path": _project_path(model["path"])}
            for model in app["models"]
        ],
        "results": _project_path(config["paths"]["results"]),
        "figures": sorted(figure["name"] for figure in app["figures"]),
    }


def _allowed(name: str, layout: dict) -> bool:
    path = PurePosixPath(name)
    if name.startswith("web/public/"):
        return path.suffix in PUBLIC_SUFFIXES
    results = layout["results"]
    if str(path.parent) == results and path.suffix == ".csv":
        return True
    if str(path.parent) == f"{results}/figures" and path.name in layout["figures"]:
        return True
    return path.suffix in MODEL_SUFFIXES and any(
        name == model["path"] or name.startswith(model["path"] + "/") for model in layout["models"]
    )


def _require_inventory(names: set[str], layout: dict) -> None:
    required = {f"web/public/{name}" for name in WEB_EXPORTS}
    required.update(f"{layout['results']}/{name}" for name in METRIC_FILES)
    required.update(f"{layout['results']}/figures/{name}" for name in layout["figures"])
    for model in layout["models"]:
        path = model["path"]
        if model["family"] in {"distilbert", "herbert"}:
            required.update(
                f"{path}/{name}" for name in ("config.json", "tokenizer.json", "xai_wrapper.json")
            )
            if not any(
                name.startswith(path + "/")
                and (
                    name.endswith(".safetensors")
                    or PurePosixPath(name).name.startswith("pytorch_model")
                )
                for name in names
            ):
                raise ValueError(f"Missing model weights in bundle: {model['id']}")
        else:
            required.add(path)
    missing = required - names
    if missing:
        raise ValueError("Missing required assets: " + ", ".join(sorted(missing)))
    if not any(
        str(PurePosixPath(name).parent) == layout["results"] and name.endswith(".csv")
        for name in names
    ):
        raise ValueError("Missing metric CSV files in bundle")


def collect_assets(root: Path) -> tuple[dict, list[Path]]:
    """Require all registered models, gallery figures and saved web exports."""
    root = root.resolve()
    layout = catalog(root)
    sources = set()
    required = [root / "web/public" / name for name in WEB_EXPORTS]
    required.extend(root / layout["results"] / "figures" / name for name in layout["figures"])
    for model in layout["models"]:
        path = root / model["path"]
        if path.is_dir():
            required.extend(
                path / name for name in ("config.json", "tokenizer.json", "xai_wrapper.json")
            )
            weights = list(path.glob("*.safetensors")) + list(path.glob("pytorch_model*.bin"))
            if not weights:
                raise ValueError(f"Missing model weights: {model['id']} ({path})")
            sources.update(file for file in path.rglob("*") if file.is_file())
        else:
            required.append(path)
    sources.update(required)
    sources.update((root / layout["results"]).glob("*.csv"))
    sources.update(
        path
        for path in (root / "web/public").rglob("*")
        if path.is_file() and path.suffix in PUBLIC_SUFFIXES
    )
    for path in sorted(sources):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required asset: {path}")
        name = path.relative_to(root).as_posix()
        if not _allowed(name, layout) or path.resolve() != path.absolute():
            raise ValueError(f"Disallowed file or symlink: {path}")
    _require_inventory({path.relative_to(root).as_posix() for path in sources}, layout)
    return layout, sorted(sources)


def export_assets(root: Path, output: Path) -> dict:
    """Write a complete portable asset ZIP using streaming checksums and ZIP64."""
    layout, sources = collect_assets(root)
    size = sum(path.stat().st_size for path in sources)
    print(
        f"Models: {len(layout['models'])}, files: {len(sources)}, data: {size / 1e9:.2f} GB",
        flush=True,
    )
    print("Packaging and checking SHA-256. Large weights may take a few minutes.", flush=True)
    return write_archive(
        root, output, sources, MANIFEST, {"kind": "xai-ui-assets", "catalog": layout}
    )


def import_assets(root: Path, archive: Path, *, replace: bool = False) -> dict:
    """Verify the whole bundle, preflight conflicts and restore files atomically.

    A failed or interrupted import can be rerun. Identical files are skipped.
    Differing files require replace=True, and each replacement is atomic.
    """
    root = root.resolve()
    layout = catalog(root)
    print("Verifying the ZIP and SHA-256 checksums of all files...", flush=True)
    with verified_archive(archive, MANIFEST) as (zip_file, manifest):
        if manifest.get("kind") != "xai-ui-assets" or manifest.get("catalog") != layout:
            raise ValueError(
                "Bundle does not match the model and figure configuration. "
                "Use the same project version as the sender."
            )
        _require_inventory(set(manifest["files"]), layout)
        pending = []
        for name, expected in manifest["files"].items():
            if not _allowed(name, layout):
                raise ValueError(f"Disallowed asset path: {name}")
            target = root / name
            if target.resolve() != target.absolute():
                raise ValueError(f"Destination path contains a symlink: {name}")
            parent = target.parent
            while parent != root:
                if parent.exists() and not parent.is_dir():
                    raise ValueError(f"Destination directory is a file: {parent}")
                parent = parent.parent
            if target.exists():
                if not target.is_file():
                    raise ValueError(f"Destination path is not a file: {name}")
                with target.open("rb") as source:
                    if _fingerprint(source) == expected:
                        continue
                if not replace:
                    raise ValueError(
                        f"Different existing file: {name}. Add --replace to overwrite it."
                    )
            pending.append(name)
        for index, name in enumerate(pending, 1):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix=".ui-import-", dir=target.parent)
            try:
                with os.fdopen(descriptor, "wb") as destination, zip_file.open(name) as source:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
                with Path(temporary).open("rb") as source:
                    if _fingerprint(source) != manifest["files"][name]:
                        raise ValueError(f"ZIP changed during import: {name}")
                if replace:
                    os.replace(temporary, target)
                else:
                    os.link(temporary, target)
                print(f"[{index}/{len(pending)}] {name}", flush=True)
            finally:
                Path(temporary).unlink(missing_ok=True)
    # Confirm that every UI dependency is present, including already existing files.
    collect_assets(root)
    return {
        "files": len(manifest["files"]),
        "written": len(pending),
        "models": len(layout["models"]),
    }
