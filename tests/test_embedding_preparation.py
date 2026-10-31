"""Real compressed streams, full-source validation and train-only filtering."""

import gzip
import hashlib
import zipfile

import pytest

from neural.embedding_preparation import prepare_vectors


@pytest.mark.parametrize("kind", ["glove", "fasttext"])
def test_complete_source_hash_and_dictionary_filter(tmp_path, kind):
    body = b"train 1 2\nvalidation 3 4\nunused 5 6\n"
    raw = (b"3 2\n" if kind == "fasttext" else b"") + body
    archive = tmp_path / "input"
    if kind == "fasttext":
        archive.write_bytes(gzip.compress(raw))
    else:
        with zipfile.ZipFile(archive, "w") as target:
            target.writestr("vectors.txt", raw)
            target.writestr("unrequested.txt", "not a vector file")
    args = dict(
        kind=kind,
        dimension=2,
        wanted={"train", "missing"},
        output_dir=tmp_path / "compact",
        member="vectors.txt",
    )
    report = prepare_vectors(archive, **args)
    assert report["uncompressed_sha256"] == hashlib.sha256(raw).hexdigest()
    assert report["source_vectors"] == 3
    assert report["matched_union_types"] == 1
    from pathlib import Path

    assert Path(report["path"]).read_bytes() == (
        (b"1 2\n" if kind == "fasttext" else b"") + b"train 1 2\n"
    )
    assert prepare_vectors(archive, **args) == report


@pytest.mark.parametrize("raw", [b"2 2\ntrain 1 2\n", b"2 2\ntrain 1 2\nunused nan 4\n"])
def test_truncation_or_invalid_unused_vector_cannot_publish(tmp_path, raw):
    archive = tmp_path / "input.gz"
    archive.write_bytes(gzip.compress(raw))
    output = tmp_path / "out"
    with pytest.raises(ValueError):
        prepare_vectors(archive, kind="fasttext", dimension=2, wanted={"train"}, output_dir=output)
    assert not list(output.glob("*.vec"))
