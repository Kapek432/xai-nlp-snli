#!/usr/bin/env python3
"""Shared helpers for the citation-evidence-audit scripts (standard library only)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

TOOL_VERSION = "0.2.0"
DEFAULT_AUDIT_DIR = ".citation-audit"

STATUSES = (
    "SUPPORTED",
    "PARTIALLY SUPPORTED",
    "CONTRADICTED",
    "NOT FOUND",
    "NOT FULL-TEXT VERIFIED",
    "SOURCE UNAVAILABLE",
    "MANUAL REVIEW",
)
EVIDENCE_STATUSES = ("SUPPORTED", "PARTIALLY SUPPORTED", "CONTRADICTED")
MIN_NOT_FOUND_SEARCH_TERMS = 3


def setup_stdio() -> None:
    """Make printing robust on consoles with a non-UTF-8 encoding (typical on Windows)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_key(key: str) -> str:
    """File-name safe form of a BibTeX key. Distinct keys always give distinct names."""
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", key).strip("._")
    if clean and clean == key:
        return clean
    return (clean[:80] or "key") + "-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:6]


class AuditPaths:
    """All files of one audit live under a single cache directory (default .citation-audit)."""

    def __init__(self, audit_dir: str = DEFAULT_AUDIT_DIR):
        self.root = Path(audit_dir)
        self.sources = self.root / "sources"
        self.manual = self.root / "manual"
        self.rejected = self.root / "rejected"
        self.text = self.root / "text"
        self.pages_png = self.root / "pages"
        self.manifest = self.root / "manifest.json"
        self.cites = self.root / "cites.jsonl"
        self.cites_meta = self.root / "cites.meta.json"
        self.keys_file = self.root / "cited-keys.txt"
        self.extracted = self.root / "extracted-pages.jsonl"
        self.findings = self.root / "findings.jsonl"
        self.verified = self.root / "findings.verified.jsonl"

    def ensure(self) -> None:
        for d in (self.root, self.sources, self.manual):
            d.mkdir(parents=True, exist_ok=True)
        gi = self.root / ".gitignore"
        if not gi.exists():
            gi.write_text("*\n", encoding="utf-8")


def read_jsonl(path):
    """Yield (line_number, object). Raises ValueError with the line number on bad JSON."""
    with open(path, "r", encoding="utf-8") as fh:
        for no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield no, json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{no}: invalid JSON ({e})") from e


def write_text_atomic(path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json_atomic(path, obj) -> None:
    write_text_atomic(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def write_jsonl_atomic(path, rows) -> None:
    write_text_atomic(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def import_pymupdf(required: bool = True):
    """Import PyMuPDF under either of its module names; reject the unrelated PyPI package 'fitz'."""
    mod = None
    try:
        import pymupdf as mod  # type: ignore
    except ImportError:
        try:
            import fitz as mod  # type: ignore
        except ImportError:
            mod = None
    if mod is None or not hasattr(mod, "Document"):
        if required:
            print(
                "Missing dependency: install PyMuPDF with `python3 -m pip install pymupdf`.\n"
                "If `import fitz` finds a different package, run `pip uninstall fitz` first.",
                file=sys.stderr,
            )
            raise SystemExit(2)
        return None
    return mod


# ---------------------------------------------------------------------------
# Text normalisation used for quote verification and searching
# ---------------------------------------------------------------------------

_DASH_TABLE = {ord(c): "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d"}
_QUOTE_TABLE = {
    0x2018: "'", 0x2019: "'", 0x201A: "'", 0x201B: "'", 0x2032: "'",
    0x201C: '"', 0x201D: '"', 0x201E: '"', 0x201F: '"', 0x2033: '"',
    0x00AB: '"', 0x00BB: '"',
}
_SOFT_HYPHEN_BREAK = re.compile("\u00ad[ \t]*\n[ \t]*")
_INVISIBLE = re.compile("[\u00ad\u200b\u200c\u200d\u2060\ufeff]")
_LINE_HYPHEN = re.compile(r"(\w)[-\u2010\u2011][ \t]*\n[ \t]*(\w)")
_WS = re.compile(r"\s+")
_INTRAWORD_HYPHEN = re.compile(r"(?<=[^\W\d_])-(?=[^\W\d_])")


def normalize_text(text: str, join_hyphens: bool = True) -> str:
    """NFKC (ligatures), drop soft hyphens, optionally glue words broken at line ends, collapse spaces.

    Symbols such as < > = % are kept on purpose: "p < 0.05" must never equal "p > 0.05".
    """
    t = unicodedata.normalize("NFKC", text or "")
    t = _SOFT_HYPHEN_BREAK.sub("", t)
    t = _INVISIBLE.sub("", t)
    if join_hyphens:
        t = _LINE_HYPHEN.sub(r"\1\2", t)
    return _WS.sub(" ", t).strip()


def squash(normalized: str, level: str) -> str:
    """Comparison key: case-folded, without any whitespace.

    level "strict": characters are compared as they are.
    level "weak":   additionally unify dash/quote variants and ignore hyphens between letters.
    Hyphens next to digits (minus signs) are never ignored.
    """
    t = normalized.casefold()
    if level == "weak":
        t = t.translate(_DASH_TABLE).translate(_QUOTE_TABLE)
        t = _INTRAWORD_HYPHEN.sub("", t)
    return _WS.sub("", t)


def text_variants(raw_text: str) -> dict:
    """Both hyphen interpretations (joined / kept) at both strictness levels for a page text."""
    out = {}
    joined = normalize_text(raw_text, True)
    kept = normalize_text(raw_text, False)
    for level in ("strict", "weak"):
        a, b = squash(joined, level), squash(kept, level)
        out[level] = [a] if a == b else [a, b]
    return out


_ELLIPSIS = re.compile(r"\s*(?:\[\s*(?:\.\.\.|\u2026)\s*\]|\.\.\.|\u2026)\s*")


def split_excerpt(excerpt: str) -> list:
    return [f.strip() for f in _ELLIPSIS.split(excerpt or "") if f.strip()]


def excerpt_candidates(excerpt: str, level: str) -> list:
    """Lists of squashed fragments to look for, in order. The unsplit excerpt is tried first."""
    cands = []
    for join in (True, False):
        full = [squash(normalize_text(excerpt, join), level)]
        if full not in cands:
            cands.append(full)
        frags = split_excerpt(excerpt)
        if len(frags) > 1:
            sq = [squash(normalize_text(f, join), level) for f in frags]
            if sq not in cands:
                cands.append(sq)
    return cands


def frags_in_order(haystacks, frags) -> bool:
    for hay in haystacks:
        pos, ok = 0, True
        for f in frags:
            i = hay.find(f, pos)
            if i < 0:
                ok = False
                break
            pos = i + len(f)
        if ok:
            return True
    return False
