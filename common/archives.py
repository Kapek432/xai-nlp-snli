"""Streaming ZIP artifacts with explicit manifests and conflict-free safe extraction."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile


def _relative(name):
    path = PurePosixPath(name)
    if (
        not name
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or str(path) != name
        or name.endswith("/")
        or name == "."
    ):
        raise ValueError(f"Unsafe archive path: {name}")
    return path


def _fingerprint(stream):
    digest = hashlib.sha256()
    size = 0
    while block := stream.read(1024 * 1024):
        digest.update(block)
        size += len(block)
    return {"size": size, "sha256": digest.hexdigest()}


def write_archive(root, output, sources, manifest_name, metadata):
    """Stream explicit files into a fresh atomic ZIP, hashing exactly the written bytes.

    Args:
        root: Trusted project root.
        output: New archive path; existing archives are never overwritten.
        sources: Regular files inside root without symlink components.
        manifest_name: Safe archive-relative path not also present in sources.
        metadata: JSON-compatible artifact fields, without schema_version or files.

    Returns:
        The written manifest.

    Raises:
        ValueError: If paths or metadata conflict or a source changes while being written.
        FileExistsError: If output already exists.
    """
    root, output = Path(root).resolve(), Path(output)
    _relative(manifest_name)
    if output.exists():
        raise FileExistsError(output)
    if {"files", "schema_version"} & metadata.keys():
        raise ValueError("Reserved archive metadata fields")
    files = {}
    for path in sorted(set(map(Path, sources))):
        if (
            not path.is_file()
            or path.is_symlink()
            or path.absolute() != path.resolve()
            or not path.resolve().is_relative_to(root)
        ):
            raise ValueError(f"Invalid or symlink source: {path}")
        name = path.relative_to(root).as_posix()
        _relative(name)
        if name == manifest_name:
            raise ValueError("Manifest conflicts with source")
        files[name] = path
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".xai-", suffix=".zip", dir=output.parent)
    os.close(fd)
    manifest = {"schema_version": 1, **metadata, "files": {}}
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
            for name, path in files.items():
                h, size = hashlib.sha256(), 0
                with path.open("rb") as src, z.open(name, "w", force_zip64=True) as dst:
                    while block := src.read(1024 * 1024):
                        dst.write(block)
                        h.update(block)
                        size += len(block)
                manifest["files"][name] = {"size": size, "sha256": h.hexdigest()}
            z.writestr(manifest_name, json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        for name, path in files.items():
            with path.open("rb") as src:
                if _fingerprint(src) != manifest["files"][name]:
                    raise ValueError(f"Source changed during packaging: {name}")
        if output.exists():
            raise FileExistsError(output)
        os.link(temp, output)
    finally:
        Path(temp).unlink(missing_ok=True)
    return manifest


@contextmanager
def verified_archive(path, manifest_name):
    """Open an archive only after validating paths, exact inventory, SHA-256 and sizes.

    Args:
        path: ZIP artifact.
        manifest_name: Expected safe manifest entry.

    Yields:
        Open ZipFile and its verified manifest.

    Raises:
        ValueError: If the inventory, paths, CRC, checksums or schema are invalid.
    """
    _relative(manifest_name)
    try:
        with ZipFile(path) as z:
            names = z.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate archive paths")
            for info in z.infolist():
                _relative(info.filename)
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError("Archive symlink is forbidden")
            if manifest_name not in names or z.getinfo(manifest_name).file_size > 32 * 1024**2:
                raise ValueError("Missing or oversized archive manifest")
            manifest = json.loads(z.read(manifest_name))
            if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), dict):
                raise ValueError("Invalid archive manifest schema")
            if set(names) != set(manifest["files"]) | {manifest_name}:
                raise ValueError("Archive inventory differs from manifest")
            for name, expected in manifest["files"].items():
                _relative(name)
                if (
                    not isinstance(expected, dict)
                    or type(expected.get("size")) is not int
                    or expected["size"] < 0
                    or not re.fullmatch(r"[0-9a-f]{64}", str(expected.get("sha256", "")))
                ):
                    raise ValueError("Invalid archive fingerprint")
                with z.open(name) as src:
                    if _fingerprint(src) != expected:
                        raise ValueError(f"Archive SHA-256 checksum mismatch: {name}")
            yield z, manifest
    except (BadZipFile, KeyError) as error:
        raise ValueError("Invalid ZIP checksum or missing archive entry") from error


def extract_verified(path, manifest_name, destination, *, allowed=None):
    """Extract verified files atomically, without replacing differing existing bytes.

    Args:
        path: Source ZIP.
        manifest_name: Required manifest.
        destination: Trusted extraction root.
        allowed: Optional predicate over archive-relative file names; rejects unknown entries.

    Returns:
        Verified manifest; the manifest itself is also extracted.

    Raises:
        ValueError: If validation, allowed paths, destination safety or existing bytes conflict.
    """
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError("Extraction root is a symlink")
    root = destination.resolve()
    with verified_archive(path, manifest_name) as (z, manifest):
        names = list(manifest["files"]) + [manifest_name]
        for name in names:
            if allowed is not None and not allowed(name):
                raise ValueError(f"Unexpected restore path: {name}")
            target = root / name
            parent = target
            while parent != root:
                if parent.is_symlink():
                    raise ValueError("Extraction symlink component")
                parent = parent.parent
            if not target.resolve().is_relative_to(root):
                raise ValueError("Extraction outside destination")
            if target.exists():
                expected = manifest["files"].get(name)
                if expected is None:
                    expected = {
                        "size": len(z.read(name)),
                        "sha256": hashlib.sha256(z.read(name)).hexdigest(),
                    }
                if not target.is_file():
                    raise ValueError(f"Existing extraction conflict: {name}")
                with target.open("rb") as src:
                    if _fingerprint(src) != expected:
                        raise ValueError(f"Existing extraction conflict: {name}")
        for name in names:
            target = root / name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temp = tempfile.mkstemp(prefix=".restore-", dir=target.parent)
            os.close(fd)
            try:
                with z.open(name) as src, Path(temp).open("wb") as dst:
                    while block := src.read(1024 * 1024):
                        dst.write(block)
                if name in manifest["files"]:
                    with Path(temp).open("rb") as src:
                        if _fingerprint(src) != manifest["files"][name]:
                            raise ValueError("Archive changed while restoring")
                if target.exists():
                    raise ValueError("Extraction target appeared during restore")
                os.link(temp, target)
            finally:
                Path(temp).unlink(missing_ok=True)
    return manifest
