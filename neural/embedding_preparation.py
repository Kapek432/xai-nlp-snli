"""Verified compression-aware extraction of train-vocabulary dictionary vectors."""

from __future__ import annotations

import gzip
import hashlib
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from common.runs import fingerprint_files


@contextmanager
def _stream(path: Path, kind: str, member: str | None):
    if kind == "glove":
        with zipfile.ZipFile(path) as archive:
            with archive.open(member) as stream:
                yield stream
    elif kind == "fasttext":
        with gzip.open(path, "rb") as stream:
            yield stream
    else:
        raise ValueError("Unknown embedding kind")


def prepare_vectors(
    archive: Path,
    *,
    kind: str,
    dimension: int,
    wanted: set[str],
    output_dir: Path,
    member: str | None = None,
) -> dict:
    """Validate and hash a whole source, keeping only exact train-vocabulary matches.

    ZIP CRC / gzip trailers are checked by reading to EOF. The text hash includes
    all original uncompressed bytes, not just the retained rows. Filtering never
    adds vectors from validation/test-only words and never normalizes the source.
    """
    before = fingerprint_files([archive], archive.parent)[archive.name]
    output_dir.mkdir(parents=True, exist_ok=True)
    found: set[str] = set()
    digest = hashlib.sha256()
    declared = None
    count = 0
    with tempfile.TemporaryDirectory(dir=output_dir) as temporary:
        body = Path(temporary) / "body"
        with body.open("wb") as target, _stream(archive, kind, member) as stream:
            for line_number, raw in enumerate(stream, 1):
                digest.update(raw)
                fields = raw.decode("utf-8").split()
                if kind == "fasttext" and line_number == 1:
                    if len(fields) != 2:
                        raise ValueError("Invalid fastText header")
                    declared, size = map(int, fields)
                    if size != dimension or declared < 1:
                        raise ValueError("Invalid fastText dimension/count")
                    continue
                if len(fields) != dimension + 1:
                    raise ValueError(f"Invalid vector dimension at source line {line_number}")
                values = np.asarray(fields[1:], dtype=np.float32)
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite vector at source line {line_number}")
                word = fields[0]
                if word in wanted:
                    if word in found:
                        raise ValueError(f"Duplicate training-vocabulary vector: {word}")
                    found.add(word)
                    target.write(raw.rstrip(b"\r\n") + b"\n")
                count += 1
        if not count or (declared is not None and declared != count) or not found:
            raise ValueError("Truncated source or no matching training vocabulary")
        compact = Path(temporary) / "compact"
        with compact.open("wb") as target, body.open("rb") as source:
            if kind == "fasttext":
                target.write(f"{len(found)} {dimension}\n".encode())
            shutil.copyfileobj(source, target)
        fingerprint = fingerprint_files([compact], compact.parent)[compact.name]
        output = output_dir / f"{kind}--{fingerprint['sha256']}.vec"
        if output.exists():
            if fingerprint_files([output], output.parent)[output.name] != fingerprint:
                raise ValueError("Existing derived vector bytes differ")
        else:
            compact.rename(output)
    after = fingerprint_files([archive], archive.parent)[archive.name]
    if before != after:
        raise ValueError("Source archive changed during preparation")
    return {
        "archive": str(archive),
        "archive_fingerprint": before,
        "uncompressed_sha256": digest.hexdigest(),
        "source_vectors": count,
        "dimension": dimension,
        "matched_union_types": len(found),
        "path": str(output),
        "derived_fingerprint": fingerprint,
        "filter": "exact_union_training_vocabulary_only",
        "subword": False,
    }
