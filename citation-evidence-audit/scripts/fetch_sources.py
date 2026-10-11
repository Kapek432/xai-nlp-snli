#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["requests", "pymupdf"]
# ///
"""Find and download legally available open-access PDFs for cited BibTeX entries.

Order of preference per entry:
  1. a PDF you placed in <audit-dir>/manual/KEY.pdf (user-provided, e.g. institutional access)
  2. a PDF referenced by a BibTeX `file` field (Zotero / JabRef), copied into manual/
  3. a PDF cached by an earlier run
  4. open-access candidates from OpenAlex, Unpaywall (optional, needs --email) and arXiv

No paywall, authentication, CAPTCHA or robots.txt restriction is bypassed.
Exit codes: 0 ok, 2 missing dependency or bad usage, 3 lookups failed (network or API problems).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
import time
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import quote, urlparse
from urllib.robotparser import RobotFileParser

from ca_common import (
    DEFAULT_AUDIT_DIR,
    TOOL_VERSION,
    AuditPaths,
    import_pymupdf,
    load_json,
    safe_key,
    setup_stdio,
    sha256_file,
    utc_now_iso,
    write_json_atomic,
)

try:
    import requests
except ImportError:
    print("Missing dependency: install with `python3 -m pip install requests`", file=sys.stderr)
    raise SystemExit(2)

OPENALEX = os.environ.get("CEA_OPENALEX_BASE", "https://api.openalex.org").rstrip("/")
UNPAYWALL = os.environ.get("CEA_UNPAYWALL_BASE", "https://api.unpaywall.org/v2").rstrip("/")
UA_TOKEN = "CitationEvidenceAudit"
UA = f"{UA_TOKEN}/{TOOL_VERSION} (open-access research verification; polite requests)"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": UA, "Accept": "application/json, application/pdf;q=0.9, */*;q=0.5"})

MAX_PDF_BYTES = 100 * 1024 * 1024
STOPWORDS = {"the", "and", "for", "with", "from", "that", "this", "using", "are", "into", "via", "its", "their"}

# ---------------------------------------------------------------------------
# BibTeX parsing
# ---------------------------------------------------------------------------

_ACCENT = re.compile(r"\\[\"'`^~=.](?:\{(\w)\}|(\w))")
_SPECIAL = {"ss": "ss", "aa": "a", "AA": "A", "ae": "ae", "AE": "AE", "oe": "oe", "OE": "OE",
            "o": "o", "O": "O", "l": "l", "L": "L", "i": "i", "j": "j"}
_SPECIAL_RE = re.compile(r"\\(ss|aa|AA|ae|AE|oe|OE|o|O|l|L|i|j)(?![A-Za-z])")
_MONTHS = {m: m.capitalize() for m in
           ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")}


def strip_tex(s: str) -> str:
    """Plain text for fuzzy matching. Do not use for DOI/URL/eprint fields."""
    s = _ACCENT.sub(lambda m: m.group(1) or m.group(2), s)
    s = _SPECIAL_RE.sub(lambda m: _SPECIAL[m.group(1)], s)
    s = re.sub(r"\\([&%$#_{}])", r"\1", s)
    s = re.sub(r"\\[A-Za-z]+\*?", "", s)
    s = s.replace("{", "").replace("}", "").replace("~", " ")
    return re.sub(r"\s+", " ", s).strip()


def clean_id_field(s: str) -> str:
    """Identifier fields must only be unescaped (\\_ -> _), never passed through strip_tex."""
    s = re.sub(r"\\url\s*", "", s)
    s = re.sub(r"\\([_%&#$])", r"\1", s)
    return s.replace("{", "").replace("}", "").strip()


def _find_close(text: str, start: int, opener: str) -> int:
    """Index of the closer matching an opener that sits just before `start`; -1 if unbalanced."""
    depth = 1 if opener == "{" else 0
    i, n = start, len(text)
    while i < n:
        c = text[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if opener == "{" and depth == 0:
                return i
        elif c == ")" and opener == "(" and depth == 0:
            return i
        i += 1
    return -1


def _read_value(s: str, i: int, macros: dict):
    """Parse one field value (with # concatenation). Returns (value, next_index)."""
    parts, n = [], len(s)
    while True:
        while i < n and s[i].isspace():
            i += 1
        if i >= n:
            break
        c = s[i]
        if c == "{":
            end = _find_close(s, i + 1, "{")
            if end < 0:
                parts.append(s[i + 1:])
                i = n
            else:
                parts.append(s[i + 1:end])
                i = end + 1
        elif c == '"':
            j, depth = i + 1, 0
            while j < n:
                ch = s[j]
                if ch == "\\":
                    j += 2
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                elif ch == '"' and depth <= 0:
                    break
                j += 1
            parts.append(s[i + 1:j])
            i = j + 1
        else:
            m = re.match(r"[A-Za-z0-9_:.+-]+", s[i:])
            if not m:
                i += 1
                break
            tok = m.group(0)
            parts.append(tok if tok.isdigit() else macros.get(tok.lower(), tok))
            i += m.end()
        while i < n and s[i].isspace():
            i += 1
        if i < n and s[i] == "#":
            i += 1
            continue
        break
    return "".join(parts), i


def _parse_fields(body: str, macros: dict) -> dict:
    fields, i, n = {}, 0, len(body)
    while i < n:
        while i < n and (body[i].isspace() or body[i] == ","):
            i += 1
        m = re.match(r"[A-Za-z][A-Za-z0-9_:+-]*", body[i:])
        if not m:
            i += 1
            continue
        name = m.group(0).lower()
        i += m.end()
        while i < n and body[i].isspace():
            i += 1
        if i >= n or body[i] != "=":
            continue
        val, i = _read_value(body, i + 1, macros)
        fields[name] = val
    return fields


ID_FIELDS = {"doi", "url", "eprint", "file", "eprinttype", "archiveprefix"}
_ENTRY_START = re.compile(r"@\s*([A-Za-z]+)\s*([{(])")


def parse_bib_text(text: str) -> list:
    macros = dict(_MONTHS)
    entries, pos = [], 0
    while True:
        m = _ENTRY_START.search(text, pos)
        if not m:
            break
        typ, opener = m.group(1).lower(), m.group(2)
        end = _find_close(text, m.end(), opener)
        body = text[m.end():end] if end >= 0 else text[m.end():]
        pos = end + 1 if end >= 0 else len(text)
        if typ == "string":
            for k, v in _parse_fields(body, macros).items():
                macros[k] = v
            continue
        if typ in ("comment", "preamble"):
            continue
        km = re.match(r"\s*([^,\s]+)\s*,?", body)
        if not km:
            continue
        raw = _parse_fields(body[km.end():], macros)
        fields = {k: (clean_id_field(v) if k in ID_FIELDS else strip_tex(v)) for k, v in raw.items()}
        entries.append({"key": km.group(1), "type": typ, **fields})
    return entries


def parse_bib(path: Path) -> list:
    return parse_bib_text(Path(path).read_text(encoding="utf-8", errors="replace"))


# ---------------------------------------------------------------------------
# Identifiers and title matching
# ---------------------------------------------------------------------------

_ARXIV_NEW = r"\d{4}\.\d{4,5}(?:v\d+)?"
_ARXIV_OLD = r"[a-z\-]+(?:\.[A-Za-z]{2})?/\d{7}(?:v\d+)?"


def arxiv_id_from_url(url: str) -> str:
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([^\s?#]+?)(?:\.pdf)?(?:[?#\s]|$)", url or "", re.I)
    return m.group(1) if m else ""


def arxiv_id(entry: dict, doi: str = "") -> str:
    ep = (entry.get("eprint") or "").strip()
    pref = ((entry.get("archiveprefix") or "") + (entry.get("eprinttype") or "")).lower()
    if ep and ("arxiv" in pref or re.fullmatch(_ARXIV_NEW, ep)):
        m = re.fullmatch(rf"(?:arxiv:)?({_ARXIV_NEW}|{_ARXIV_OLD})", ep, re.I)
        if m:
            return m.group(1)
    aid = arxiv_id_from_url(entry.get("url", ""))
    if aid:
        return aid
    if doi.lower().startswith("10.48550/arxiv."):
        return doi[len("10.48550/arxiv."):]
    for field in ("journal", "note", "howpublished", "booktitle", "series"):
        m = re.search(rf"arxiv:\s*({_ARXIV_NEW}|{_ARXIV_OLD})", entry.get(field, ""), re.I)
        if m:
            return m.group(1)
    return ""


def doi_from(entry: dict) -> str:
    for raw in (entry.get("doi", ""), entry.get("url", "")):
        m = re.search(r"10\.\d{4,9}/[^\s<>\"{}]+", raw, re.I)
        if m:
            d = m.group(0).rstrip(".,;")
            while d.endswith(")") and d.count(")") > d.count("("):
                d = d[:-1]
            return d.lower()
    return ""


def norm_title(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def title_similarity(a: str, b: str) -> float:
    a, b = norm_title(a), norm_title(b)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def same_work(a: str, b: str, thr: float = 0.92) -> bool:
    return title_similarity(a, b) >= thr


def first_author_family(author_field: str) -> str:
    if not author_field:
        return ""
    first = re.split(r"\s+and\s+", author_field)[0].strip()
    if not first or first.lower() == "others":
        return ""
    fam = first.split(",")[0] if "," in first else first.split()[-1]
    return norm_title(fam)


def author_matches(entry: dict, work: dict):
    fam = first_author_family(entry.get("author", ""))
    names = [norm_title((a.get("author") or {}).get("display_name", "")) for a in work.get("authorships") or []]
    names = [n for n in names if n]
    if not fam or not names:
        return None
    return any(re.search(rf"\b{re.escape(fam)}\b", n) for n in names)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

_last_request = {}
EMAIL = ""
RETRIES = 3


def throttle(url: str, base_sleep: float) -> None:
    host = urlparse(url).netloc
    interval = max(base_sleep, 3.0 if host.endswith("arxiv.org") else 0.0)
    wait = _last_request.get(host, 0) + interval - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request[host] = time.monotonic()


def get_json(url, params=None, retries=None, base_sleep=0.5):
    """Return (data, error). error is None, 'not_found' or 'lookup_failed: <kind>: <detail>'."""
    retries = RETRIES if retries is None else retries
    err = "lookup_failed: rate_limited"
    params = dict(params or {})
    if EMAIL and "openalex" in url:
        params.setdefault("mailto", EMAIL)
    for attempt in range(retries):
        throttle(url, base_sleep)
        try:
            r = SESSION.get(url, params=params, timeout=25)
        except (requests.ConnectionError, requests.Timeout) as e:
            err = f"lookup_failed: network: {type(e).__name__}"
            time.sleep(1 + attempt)
            continue
        except requests.RequestException as e:
            return None, f"lookup_failed: request: {type(e).__name__}"
        if r.status_code == 404:
            return None, "not_found"
        if r.status_code == 429 or r.status_code >= 500:
            err = f"lookup_failed: http {r.status_code}"
            try:
                delay = min(30.0, float(r.headers.get("Retry-After", 2 ** attempt)))
            except ValueError:
                delay = 2 ** attempt
            time.sleep(delay)
            continue
        if r.status_code >= 400:
            return None, f"lookup_failed: http {r.status_code}"
        try:
            return r.json(), None
        except ValueError:
            return None, "lookup_failed: bad_json"
    return None, err


_robots = {}


def robots_state(url: str):
    """True (allowed), False (disallowed) or None (robots.txt unreachable; RFC 9309 says treat as disallow)."""
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        try:
            r = SESSION.get(base + "/robots.txt", timeout=15)
            if r.status_code == 200:
                rp = RobotFileParser()
                rp.parse(r.text.splitlines())
                _robots[base] = rp
            elif 400 <= r.status_code < 500:
                _robots[base] = "allow"
            else:
                _robots[base] = "unreachable"
        except requests.RequestException:
            _robots[base] = "unreachable"
    st = _robots[base]
    if st == "allow":
        return True
    if st == "unreachable":
        return None
    return st.can_fetch(UA_TOKEN, url)


def download_pdf(url: str, dest_tmp: Path) -> dict:
    try:
        with SESSION.get(url, timeout=45, stream=True, allow_redirects=True) as r:
            r.raise_for_status()
            ctype = (r.headers.get("Content-Type") or "").lower()
            h, total, first = hashlib.sha256(), 0, True
            with open(dest_tmp, "wb") as fh:
                for chunk in r.iter_content(1024 * 64):
                    if not chunk:
                        continue
                    if first:
                        first = False
                        if not chunk.lstrip()[:5] == b"%PDF-":
                            return {"ok": False, "reason": f"response is not a PDF (Content-Type: {ctype or 'unknown'})"}
                    total += len(chunk)
                    if total > MAX_PDF_BYTES:
                        return {"ok": False, "reason": "file exceeds 100 MB safety limit"}
                    h.update(chunk)
                    fh.write(chunk)
            if total == 0:
                return {"ok": False, "reason": "empty response"}
            return {"ok": True, "bytes": total, "sha256": h.hexdigest(), "final_url": r.url, "content_type": ctype}
    except requests.RequestException as e:
        return {"ok": False, "reason": f"{type(e).__name__}: {e}"}


def validate_pdf(path: Path, title: str) -> dict:
    """Open the PDF and check that the first pages mention the cited title (guards against wrong papers)."""
    mod = import_pymupdf(required=False)
    if mod is None:
        return {"valid": True, "identity": "unchecked", "note": "PyMuPDF not installed"}
    try:
        with mod.open(str(path)) as doc:
            if doc.needs_pass:
                return {"valid": False, "reason": "PDF is password protected"}
            if doc.page_count == 0:
                return {"valid": False, "reason": "PDF has no pages"}
            text = " ".join(doc[i].get_text("text") for i in range(min(2, doc.page_count)))
            pages = doc.page_count
    except Exception as e:
        return {"valid": False, "reason": f"cannot open PDF: {e}"}
    toks = [t for t in norm_title(title).split() if len(t) >= 3 and t not in STOPWORDS]
    hay = " " + norm_title(text) + " "
    if len(norm_title(text)) < 40:
        return {"valid": True, "identity": "no_text", "page_count": pages}
    if len(toks) < 3:
        return {"valid": True, "identity": "unchecked", "page_count": pages}
    overlap = sum(1 for t in toks if f" {t} " in hay) / len(toks)
    return {"valid": True, "identity": "match" if overlap >= 0.6 else "mismatch",
            "title_overlap": round(overlap, 2), "page_count": pages}


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

VERSION_RANK = {"publishedVersion": 0, "acceptedVersion": 1, "submittedVersion": 2}


def _candidates_from_openalex(work: dict) -> list:
    out, locs = [], []
    if work.get("best_oa_location"):
        locs.append(work["best_oa_location"])
    locs += work.get("locations") or []
    for loc in locs:
        if not loc:
            continue
        base = {"version": loc.get("version"), "license": loc.get("license"),
                "host": (loc.get("source") or {}).get("display_name"),
                "landing_page_url": loc.get("landing_page_url"), "source": "OpenAlex"}
        if loc.get("pdf_url"):
            out.append({**base, "url": loc["pdf_url"]})
            continue
        aid = arxiv_id_from_url(loc.get("landing_page_url") or "")
        if aid:
            out.append({**base, "url": f"https://arxiv.org/pdf/{aid}.pdf", "source": "OpenAlex (arXiv landing page)",
                        "version": base["version"] or "submittedVersion"})
    return out


def _candidates_from_unpaywall(data: dict) -> list:
    out = []
    for loc in data.get("oa_locations") or []:
        if loc.get("url_for_pdf"):
            out.append({"url": loc["url_for_pdf"], "version": loc.get("version"), "license": loc.get("license"),
                        "host": loc.get("repository_institution") or loc.get("host_type"),
                        "landing_page_url": loc.get("url_for_landing_page"), "source": "Unpaywall"})
    return out


def discover(entry: dict, args) -> dict:
    doi = doi_from(entry)
    title = entry.get("title", "")
    aid = arxiv_id(entry, doi)
    rec = {
        "key": entry["key"], "safe_key": safe_key(entry["key"]), "type": entry.get("type"), "title": title,
        "doi": doi, "arxiv_id": aid, "authors": entry.get("author", ""), "year": entry.get("year", ""),
        "landing_url": ("https://doi.org/" + doi) if doi else entry.get("url", ""),
        "pdf_candidates": [], "lookup_errors": [], "title_match": None, "author_match": None,
        "status": "NO_OPEN_ACCESS_PDF_FOUND",
    }
    work, notes = None, []
    if doi:
        data, err = get_json(f"{OPENALEX}/works/" + "https://doi.org/" + quote(doi, safe="/:"), base_sleep=args.sleep)
        if err and err != "not_found":
            rec["lookup_errors"].append(f"openalex doi lookup: {err}")
        if data:
            sim = title_similarity(title, data.get("title") or "") if title and data.get("title") else None
            rec["title_match"] = None if sim is None else round(sim, 3)
            if sim is not None and sim < 0.5:
                rec["status"] = "IDENTITY_MISMATCH"
                notes.append(f"DOI {doi} resolves to a differently titled work: {data.get('title')!r}")
            else:
                work = data
                rec["author_match"] = author_matches(entry, data)
    if work is None and title and not any("network" in e for e in rec["lookup_errors"]):
        data, err = get_json(f"{OPENALEX}/works", {"search": title, "per-page": 5}, base_sleep=args.sleep)
        if err and err != "not_found":
            rec["lookup_errors"].append(f"openalex title search: {err}")
        best, best_sim = None, 0.0
        for cand in (data or {}).get("results", []):
            sim = title_similarity(title, cand.get("title") or "")
            if sim >= args.min_title_sim and author_matches(entry, cand) is not False and sim > best_sim:
                best, best_sim = cand, sim
        if best:
            work = best
            rec["title_match"] = round(best_sim, 3)
            rec["author_match"] = author_matches(entry, best)
            rec["status"] = "NO_OPEN_ACCESS_PDF_FOUND"
            notes.append("matched by title search (no usable DOI)")
    cands = []
    if work:
        rec["resolved_title"] = work.get("title")
        rec["resolved_doi"] = work.get("doi")
        rec["open_access"] = (work.get("open_access") or {}).get("is_oa")
        cands += _candidates_from_openalex(work)
    unpaywall_doi = doi
    if not unpaywall_doi and work:
        unpaywall_doi = (work.get("doi") or "").replace("https://doi.org/", "").lower()
    if EMAIL and unpaywall_doi:
        data, err = get_json(f"{UNPAYWALL}/{quote(unpaywall_doi, safe='/:')}", {"email": EMAIL}, base_sleep=args.sleep)
        if err and err != "not_found":
            rec["lookup_errors"].append(f"unpaywall: {err}")
        if data:
            cands += _candidates_from_unpaywall(data)
    if aid:
        cands.append({"url": f"https://arxiv.org/pdf/{aid}.pdf", "version": "submittedVersion", "license": None,
                      "host": "arXiv", "source": "arXiv id in BibTeX", "landing_page_url": f"https://arxiv.org/abs/{aid}",
                      "explicit": not doi})
    seen, uniq = set(), []
    for c in cands:
        if c["url"] not in seen:
            seen.add(c["url"])
            uniq.append(c)
    uniq.sort(key=lambda c: -1 if c.get("explicit") else VERSION_RANK.get(c.get("version"), 3))
    rec["pdf_candidates"] = uniq
    if uniq:
        rec["status"] = "OA_PDF_CANDIDATE_FOUND"
    elif rec["lookup_errors"]:
        rec["status"] = "LOOKUP_FAILED"
    if notes:
        rec["notes"] = notes
    return rec


# ---------------------------------------------------------------------------
# Local PDFs
# ---------------------------------------------------------------------------

def find_manual(paths: AuditPaths, key: str):
    sk = safe_key(key)
    for name in (f"{sk}.pdf", f"{key}.pdf"):
        p = paths.manual / name
        if p.is_file() and p.read_bytes()[:1024].lstrip()[:5] == b"%PDF-":
            return p
    return None


def pdfs_from_file_field(val: str, bib_dir: Path) -> list:
    out = []
    if not val:
        return out
    for part in val.replace("\\:", "\x00").split(";"):
        bits = [b.replace("\x00", ":") for b in part.split(":")]
        options = bits + [":".join(bits[1:-1]), ":".join(bits[:-1])]
        for cand in options:
            cand = cand.strip()
            if cand.lower().endswith(".pdf"):
                p = Path(cand)
                p = p if p.is_absolute() else bib_dir / p
                if p.is_file():
                    out.append(p)
                    break
    return out


def file_record(path: Path, provenance: str) -> dict:
    return {"ok": True, "cached": False, "path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path),
            "retrieved_at": utc_now_iso(), "provenance": provenance, "version": None, "license": None, "url": None}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def try_download(rec: dict, entry: dict, paths: AuditPaths, args, prior: dict):
    """Walk the candidate list; first valid, identity-checked PDF wins."""
    for cand in rec["pdf_candidates"]:
        url = cand["url"]
        dest = paths.sources / f"{rec['safe_key']}__{hashlib.sha256(url.encode()).hexdigest()[:10]}.pdf"
        if dest.exists() and dest.stat().st_size > 1000 and dest.read_bytes()[:1024].lstrip()[:5] == b"%PDF-":
            old = (prior or {}).get("download") or {}
            same = old.get("path") == str(dest) and old.get("retrieved_at")
            return {"ok": True, "cached": True, "path": str(dest), "bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest), "url": url, "version": cand.get("version"),
                    "license": cand.get("license"), "host": cand.get("host"),
                    "retrieved_at": old["retrieved_at"] if same else
                    datetime.fromtimestamp(dest.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "provenance": "open-access download (cached)"}
        allowed = robots_state(url)
        if allowed is not True:
            cand["download_error"] = ("blocked by robots.txt" if allowed is False
                                      else "robots.txt unreachable (treated as disallow, RFC 9309)")
            continue
        throttle(url, args.sleep)
        tmp = dest.with_suffix(".part")
        res = download_pdf(url, tmp)
        if not res.get("ok"):
            cand["download_error"] = res.get("reason")
            tmp.unlink(missing_ok=True)
            continue
        check = validate_pdf(tmp, entry.get("title", ""))
        cand["pdf_check"] = check
        if not check.get("valid"):
            cand["download_error"] = check.get("reason")
            tmp.unlink(missing_ok=True)
            continue
        if check.get("identity") == "mismatch":
            paths.rejected.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp), str(paths.rejected / dest.name))
            cand["download_error"] = (f"PDF does not look like the cited work (title overlap "
                                      f"{check.get('title_overlap')}); moved to rejected/")
            continue
        os.replace(tmp, dest)
        return {**res, "ok": True, "cached": False, "path": str(dest), "url": url, "version": cand.get("version"),
                "license": cand.get("license"), "host": cand.get("host"), "retrieved_at": utc_now_iso(),
                "provenance": "open-access download", "pdf_check": check}
    return None


def should_skip(prior, args, paths: AuditPaths, key: str) -> bool:
    """Skip work already done: cached downloads and settled negative results (unless --refresh)."""
    if not prior or args.refresh:
        return False
    st = prior.get("status")
    if st in ("PDF_DOWNLOADED", "PDF_CACHED"):
        path = (prior.get("download") or {}).get("path")
        return bool(path and Path(path).exists()) and not find_manual(paths, key)
    if st in ("NO_OPEN_ACCESS_PDF_FOUND", "IDENTITY_MISMATCH"):
        return not find_manual(paths, key)
    return False


def select_entries(args, paths: AuditPaths, entries: list):
    by_key = {}
    for e in entries:
        if e["key"] in by_key:
            print(f"warning: duplicate BibTeX key {e['key']!r}, the last definition is used", file=sys.stderr)
        by_key[e["key"]] = e
    wanted = None
    if args.keys:
        wanted = [k.strip() for k in args.keys.split(",") if k.strip()]
    elif args.keys_file and Path(args.keys_file).exists():
        wanted = [k.strip() for k in Path(args.keys_file).read_text(encoding="utf-8").splitlines() if k.strip()]
    elif not args.all_bib and paths.keys_file.exists():
        wanted = [k.strip() for k in paths.keys_file.read_text(encoding="utf-8").splitlines() if k.strip()]
        print(f"Using cited keys from {paths.keys_file} ({len(wanted)} keys); pass --all-bib to fetch every entry.")
    if wanted is None:
        return list(by_key.values()), []
    missing = [k for k in wanted if k not in by_key]
    return [by_key[k] for k in wanted if k in by_key], missing


def main():
    setup_stdio()
    global EMAIL, RETRIES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR, help="cache directory (default %(default)s)")
    ap.add_argument("--bib", nargs="+", help="BibTeX file(s); default: bib files found by extract_citations.py, else *.bib")
    ap.add_argument("--keys", help="comma separated BibTeX keys to process")
    ap.add_argument("--keys-file", help="file with one key per line (default: <audit-dir>/cited-keys.txt if present)")
    ap.add_argument("--all-bib", action="store_true", help="process every bib entry, not only cited keys")
    ap.add_argument("--limit", type=int, default=0, help="process only the first N selected entries")
    ap.add_argument("--sleep", type=float, default=0.5, help="minimum delay between requests to one host (arXiv: at least 3 s)")
    ap.add_argument("--email", default=os.environ.get("CEA_EMAIL", os.environ.get("UNPAYWALL_EMAIL", "")),
                    help="contact address for the OpenAlex polite pool and Unpaywall (optional; env CEA_EMAIL)")
    ap.add_argument("--min-title-sim", type=float, default=0.92, help="title similarity needed for title-search matches")
    ap.add_argument("--retries", type=int, default=3, help="attempts per API request (default %(default)s)")
    ap.add_argument("--refresh", action="store_true", help="retry entries that earlier ended without an open-access PDF")
    args = ap.parse_args()

    EMAIL = args.email.strip()
    RETRIES = max(1, args.retries)
    if EMAIL:
        SESSION.headers["User-Agent"] = f"{UA}; mailto:{EMAIL}"
    paths = AuditPaths(args.audit_dir)
    paths.ensure()

    bib_files = [Path(b) for b in (args.bib or [])]
    if not bib_files:
        meta = load_json(paths.cites_meta, {})
        bib_files = [Path(b) for b in meta.get("bib_files", [])] or sorted(Path(".").glob("*.bib"))
    bib_files = [b for b in bib_files if b.exists()]
    if not bib_files:
        ap.error("no BibTeX file found; pass --bib FILE")
    entries = []
    for b in bib_files:
        for e in parse_bib(b):
            e["_bib_dir"] = str(b.parent)
            entries.append(e)
    selected, missing = select_entries(args, paths, entries)
    if args.limit:
        selected = selected[:args.limit]

    prev = load_json(paths.manifest, {}) or {}
    sources = {s["key"]: s for s in prev.get("sources", [])}
    manifest = {"schema": 2, "tool_version": TOOL_VERSION, "bib_files": [str(b) for b in bib_files],
                "generated_at": prev.get("generated_at") or utc_now_iso(), "updated_at": utc_now_iso(),
                "notice": "Only legally accessible open-access copies (or files you supplied) were used; "
                          "no paywall, authentication or robots.txt bypass.",
                "sources": []}
    order = []

    def save():
        manifest["updated_at"] = utc_now_iso()
        manifest["sources"] = [sources[k] for k in order if k in sources] + \
                              [s for k, s in sources.items() if k not in order]
        write_json_atomic(paths.manifest, manifest)

    for k in missing:
        sources[k] = {"key": k, "safe_key": safe_key(k), "status": "NOT_IN_BIB", "download": None,
                      "usable_pdf": False, "title": "", "expected_manual_filename": f"{safe_key(k)}.pdf"}
        order.append(k)

    consecutive_net, aborted = 0, False
    for ix, entry in enumerate(selected, 1):
        key = entry["key"]
        order.append(key)
        print(f"[{ix}/{len(selected)}] {key} - {(entry.get('title') or '(no title)')[:90]}")
        prior = sources.get(key)
        if should_skip(prior, args, paths, key):
            print(f"    skipped (status {prior['status']}); use --refresh to retry")
            continue
        rec = {"key": key, "safe_key": safe_key(key), "type": entry.get("type"), "title": entry.get("title", ""),
               "doi": doi_from(entry), "arxiv_id": arxiv_id(entry, doi_from(entry)), "authors": entry.get("author", ""),
               "year": entry.get("year", ""), "landing_url": entry.get("url", ""), "pdf_candidates": [],
               "lookup_errors": [], "download": None, "expected_manual_filename": f"{safe_key(key)}.pdf"}
        manual = find_manual(paths, key)
        local = None
        if not manual:
            for p in pdfs_from_file_field(entry.get("file", ""), Path(entry.get("_bib_dir", "."))):
                local = p
                break
        if manual:
            rec.update(status="PDF_MANUAL", download=file_record(manual, "user-provided (manual/)"))
        elif local:
            dest = paths.manual / f"{safe_key(key)}.pdf"
            shutil.copyfile(local, dest)
            rec.update(status="PDF_LOCAL_FILE", download=file_record(dest, f"user-provided (BibTeX file field: {local})"))
        else:
            rec.update(discover(entry, args))
            dl = try_download(rec, entry, paths, args, prior)
            if dl:
                rec["download"] = dl
                rec["status"] = "PDF_CACHED" if dl.get("cached") else "PDF_DOWNLOADED"
            elif rec["pdf_candidates"]:
                rec["status"] = "DOWNLOAD_FAILED"
        dl = rec.get("download")
        rec["usable_pdf"] = bool(dl and dl.get("ok"))
        rec["access_level"] = "full_text" if rec["usable_pdf"] else "none"
        sources[key] = rec
        save()
        print(f"    -> {rec['status']}")
        net_fail = rec["status"] == "LOOKUP_FAILED" and any("network" in e for e in rec["lookup_errors"])
        consecutive_net = consecutive_net + 1 if net_fail else 0
        if consecutive_net >= 3:
            print("\nNetwork looks unavailable (3 consecutive network failures). Stopping early; "
                  "the manifest keeps everything done so far. Re-run later or add PDFs to "
                  f"{paths.manual}/", file=sys.stderr)
            aborted = True
            break
    save()
    counts = {}
    for k in order:
        s = sources.get(k)
        if s:
            counts[s["status"]] = counts.get(s["status"], 0) + 1
    print("\nSummary:", counts)
    print(f"Manifest: {paths.manifest}")
    if missing:
        print(f"warning: cited keys missing from the bib file(s): {', '.join(missing)}", file=sys.stderr)
    unresolved = [s["key"] for s in sources.values() if s.get("status") == "NO_OPEN_ACCESS_PDF_FOUND"]
    if unresolved:
        print(f"{len(unresolved)} source(s) have no open-access PDF. For those you can place KEY.pdf in "
              f"{paths.manual}/ (see expected_manual_filename in the manifest) and re-run.")
    if aborted or counts.get("LOOKUP_FAILED"):
        print("exit 3: some lookups failed, so 'no source' in the manifest may only mean 'lookup failed'.", file=sys.stderr)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
