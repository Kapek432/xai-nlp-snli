#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
"""Mechanically verify every evidence excerpt in findings.jsonl against the extracted source text.

Input : <audit-dir>/findings.jsonl (one JSON object per line, written by the agent; the last line
        with a given `id` wins, so the file can be appended to and resumed)
Output: <audit-dir>/findings.verified.jsonl with `model_status` (what the agent proposed), `status`
        (final) and `quote_check`. Anything that cannot be proven mechanically is set to MANUAL REVIEW.

Finding fields: id, cite_id, file, line, claim, claim_type, key, status, pdf_page, excerpt, section,
printed_page, assessment, suggested_action, search_terms, access_level, notes.

Quote check results:
  match        excerpt found on the stated page (or spanning it and a neighbour) after normalisation
               (NFKC ligatures, soft hyphens, line-end hyphenation, whitespace, case). Symbols such as
               < > = % and minus signs are compared exactly. '[...]' or '...' in an excerpt splits it
               into fragments that must appear in order.
  weak_match   differs only in dash/quote variants or hyphenation inside words; needs a visual check
  wrong_page   found, but on other page(s): see found_pages
  no_match     not found anywhere in the extracted text of this key
  too_short    excerpt too short to prove anything
  no_source_text / bad_input   cannot be checked
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from ca_common import (
    DEFAULT_AUDIT_DIR,
    EVIDENCE_STATUSES,
    MIN_NOT_FOUND_SEARCH_TERMS,
    STATUSES,
    AuditPaths,
    excerpt_candidates,
    frags_in_order,
    normalize_text,
    read_jsonl,
    setup_stdio,
    split_excerpt,
    squash,
    text_variants,
    write_jsonl_atomic,
)

MIN_EXCERPT_CHARS = 20
NUM_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)?")


class Pages:
    def __init__(self, path):
        self.by_key, self.meta, self._var = {}, {}, {}
        for _, r in read_jsonl(path):
            if "error" in r or "pdf_page" not in r:
                continue
            self.by_key.setdefault(r["key"], {})
            # several PDFs per key: keep the first file, it is the preferred (manual/primary) one
            first = self.meta.setdefault(r["key"], r["file"])
            if r["file"] == first:
                self.by_key[r["key"]][r["pdf_page"]] = r
        self.keys = set(self.by_key)

    def variants(self, key, page):
        k = (key, page)
        if k not in self._var:
            self._var[k] = text_variants(self.by_key[key][page]["text"])
        return self._var[k]

    def window(self, key, nums, level):
        texts = [self.by_key[key][n]["text"] for n in nums if n in self.by_key[key]]
        if not texts:
            return []
        if len(nums) == 1:
            return self.variants(key, nums[0])[level]
        return text_variants("\n".join(texts))[level]


def found_in(pages: Pages, key, nums, excerpt, level):
    hay = pages.window(key, nums, level)
    return bool(hay) and any(frags_in_order(hay, c) for c in excerpt_candidates(excerpt, level))


def check_excerpt(pages: Pages, key: str, page, excerpt: str) -> dict:
    res = {"result": None, "found_pages": [], "notes": []}
    if len(squash(normalize_text(excerpt), "strict")) < MIN_EXCERPT_CHARS:
        res["result"] = "too_short"
        return res
    if key not in pages.by_key:
        res["result"] = "no_source_text"
        return res
    avail = pages.by_key[key]
    if page not in avail:
        res["notes"].append(f"pdf_page {page} does not exist in the source (1..{max(avail)})")
        page = None
    for level, label in (("strict", "match"), ("weak", "weak_match")):
        if page is not None:
            if found_in(pages, key, [page], excerpt, level):
                res["result"], res["found_pages"] = label, [page]
                return res
            for nb in (page + 1, page - 1):
                if nb in avail and not found_in(pages, key, [nb], excerpt, level):
                    nums = sorted([page, nb])
                    if found_in(pages, key, nums, excerpt, level):
                        res["result"], res["found_pages"] = label, nums
                        res["notes"].append("excerpt spans a page break")
                        return res
    for level in ("strict", "weak"):
        hits = [p for p in sorted(avail) if found_in(pages, key, [p], excerpt, level)]
        if hits:
            res["result"], res["found_pages"] = "wrong_page", hits
            res["notes"].append("found only on " + ", ".join(map(str, hits)) + (" (weak comparison)" if level == "weak" else ""))
            return res
    for level in ("strict", "weak"):
        for p in sorted(avail):
            if p + 1 in avail and found_in(pages, key, [p, p + 1], excerpt, level):
                res["result"], res["found_pages"] = "wrong_page", [p, p + 1]
                res["notes"].append(f"found only spanning pages {p}-{p + 1}")
                return res
    res["result"] = "no_match"
    return res


def numbers_missing(claim: str, excerpt: str) -> list:
    def nums(t):
        return {n.replace(",", ".").lstrip("+") for n in NUM_RE.findall(t or "")}
    out = []
    for n in sorted(nums(claim)):
        digits = n.lstrip("-")
        if re.fullmatch(r"(19|20)\d{2}", digits):
            continue
        if n not in nums(excerpt) and digits not in nums(excerpt):
            out.append(n)
    return out


def verify_one(f: dict, pages: Pages, accept_weak: bool) -> dict:
    out = dict(f)
    out["model_status"] = f.get("status")
    out["warnings"] = []
    status = f.get("status")
    downgrade = None
    key = f.get("key")
    if status not in STATUSES:
        downgrade = f"invalid status {status!r}"
    elif not key:
        downgrade = "finding has no source key"
    elif status in EVIDENCE_STATUSES:
        excerpt, page = f.get("excerpt"), f.get("pdf_page")
        if not excerpt or not isinstance(page, int):
            downgrade = "status requires `excerpt` and integer `pdf_page`"
            out["quote_check"] = {"result": "bad_input", "found_pages": [], "notes": []}
        else:
            qc = check_excerpt(pages, key, page, excerpt)
            out["quote_check"] = qc
            n_words = len(excerpt.split())
            if n_words > 60:
                out["warnings"].append(f"excerpt is long ({n_words} words); keep quotes short")
            if qc["result"] == "match":
                pass
            elif qc["result"] == "weak_match" and accept_weak:
                out["warnings"].append("weak_match accepted by --accept-weak; confirm visually")
            else:
                downgrade = f"quote check: {qc['result']}" + (f" ({'; '.join(qc['notes'])})" if qc["notes"] else "")
                if qc["result"] == "wrong_page":
                    out["suggested_pdf_page"] = qc["found_pages"][0]
            if status == "SUPPORTED":
                miss = numbers_missing(f.get("claim", ""), excerpt)
                if miss:
                    out["warnings"].append("numbers in the claim not present in the excerpt: " + ", ".join(miss))
            rec = pages.by_key.get(key, {}).get(page)
            if rec and ("LOW_TEXT_OR_POSSIBLE_SCAN" in rec.get("warnings", []) or rec.get("ocr")):
                out["warnings"].append("page has weak text extraction (scan/OCR); verify the quote visually")
    elif status == "NOT FOUND":
        terms = [t for t in (f.get("search_terms") or []) if str(t).strip()]
        if key not in pages.by_key:
            downgrade = "NOT FOUND needs extracted full text of the source"
        elif len(set(terms)) < MIN_NOT_FOUND_SEARCH_TERMS:
            downgrade = f"NOT FOUND needs at least {MIN_NOT_FOUND_SEARCH_TERMS} distinct `search_terms`"
        else:
            hits = {}
            for t in terms:
                cands = excerpt_candidates(str(t), "weak")
                hits[t] = [p for p in sorted(pages.by_key[key])
                           if any(frags_in_order(pages.variants(key, p)["weak"], c) for c in cands)]
            out["search_hits"] = hits
            if any(hits.values()):
                out["warnings"].append("some search_terms do occur in the source (see search_hits); make sure "
                                       "they were not relevant evidence")
    elif status == "NOT FULL-TEXT VERIFIED" and key in pages.by_key:
        out["warnings"].append("full text of this key was extracted; abstract-only status may be outdated")
    if downgrade:
        out["status"] = "MANUAL REVIEW"
        out["downgrade_reason"] = downgrade
    return out


def main():
    setup_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR)
    ap.add_argument("--findings")
    ap.add_argument("--pages")
    ap.add_argument("--output")
    ap.add_argument("--accept-weak", action="store_true", help="keep status on weak_match (dash/quote/hyphen differences)")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any finding was downgraded")
    args = ap.parse_args()
    paths = AuditPaths(args.audit_dir)
    fpath = args.findings or paths.findings
    ppath = args.pages or paths.extracted
    for p in (fpath, ppath):
        if not Path(p).exists():
            ap.error(f"file not found: {p}")
    pages = Pages(ppath)
    latest = {}
    for no, f in read_jsonl(fpath):
        if "id" not in f:
            f["id"] = f"line{no}"
        latest[f["id"]] = f
    results = [verify_one(f, pages, args.accept_weak) for f in latest.values()]
    out = args.output or paths.verified
    write_jsonl_atomic(out, results)
    final = Counter(r["status"] for r in results)
    downgraded = [r for r in results if r.get("downgrade_reason")]
    qc = Counter(r["quote_check"]["result"] for r in results if "quote_check" in r)
    print(f"Verified {len(results)} finding(s) -> {out}")
    print("Final status counts:", dict(final))
    print("Quote checks:", dict(qc))
    for r in downgraded:
        print(f"  downgraded {r['id']}: {r['model_status']} -> MANUAL REVIEW ({r['downgrade_reason']})")
    for r in results:
        for w in r["warnings"]:
            print(f"  warning {r['id']}: {w}")
    if args.strict and downgraded:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
