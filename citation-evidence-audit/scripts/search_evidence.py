#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
"""Search the extracted text of cited sources and print page numbers with snippets.

Examples:
  search_evidence.py --list
  search_evidence.py --key vaswani2017 --query "scaled dot-product" --query "softmax"
  search_evidence.py --key vaswani2017 --query "BLEU score" --page 8
  search_evidence.py --key vaswani2017 --all-words attention heads --context 200
  search_evidence.py --query "p < 0.05" --regex

Matching ignores case, line breaks, ligatures and hyphenation at line ends. Snippets come from the
normalised page text; for the exact characters use the page text itself before quoting it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from ca_common import DEFAULT_AUDIT_DIR, AuditPaths, read_jsonl, setup_stdio


def flexible_pattern(query: str):
    parts = [re.escape(p) for p in query.split()]
    return re.compile(r"\s+".join(parts), re.I) if parts else None


def snippet(text: str, start: int, end: int, ctx: int) -> str:
    a, b = max(0, start - ctx), min(len(text), end + ctx)
    return ("..." if a else "") + text[a:b] + ("..." if b < len(text) else "")


def main():
    setup_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR)
    ap.add_argument("--pages-file")
    ap.add_argument("--key", action="append", help="BibTeX key (repeatable); default: all keys")
    ap.add_argument("--query", action="append", default=[], help="phrase to find (repeatable)")
    ap.add_argument("--all-words", nargs="+", help="pages that contain all of these words, in any order")
    ap.add_argument("--regex", action="store_true", help="treat --query as a regular expression")
    ap.add_argument("--page", type=int, help="restrict to this PDF page")
    ap.add_argument("--context", type=int, default=120, help="characters of context around a hit")
    ap.add_argument("--max", type=int, default=10, help="maximum hits per query and key")
    ap.add_argument("--list", action="store_true", help="list extracted keys with page counts")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()
    paths = AuditPaths(args.audit_dir)
    src = args.pages_file or paths.extracted
    try:
        rows = [r for _, r in read_jsonl(src)]
    except OSError:
        ap.error(f"{src} not found; run extract_evidence.py first")
    pages = {}
    for r in rows:
        if "pdf_page" in r:
            pages.setdefault(r["key"], []).append(r)
    if args.list:
        for k in sorted(pages):
            low = sum(1 for r in pages[k] if r.get("extraction_warning"))
            print(f"{k}\t{len(pages[k])} pages\t{low} low-text\t{pages[k][0]['file']}")
        return
    keys = args.key or sorted(pages)
    unknown = [k for k in keys if k not in pages]
    for k in unknown:
        print(f"warning: no extracted text for key {k!r}", file=sys.stderr)
    if not args.query and not args.all_words:
        ap.error("give --query or --all-words")
    results = []
    for k in keys:
        if k not in pages:
            continue
        recs = [r for r in pages[k] if args.page is None or r["pdf_page"] == args.page]
        queries = list(args.query)
        for q in queries:
            pat = re.compile(q, re.I) if args.regex else flexible_pattern(q)
            n = 0
            for r in recs:
                for m in pat.finditer(r["text_norm"]):
                    results.append({"key": k, "query": q, "pdf_page": r["pdf_page"], "page_label": r.get("page_label"),
                                    "section": r.get("section"), "snippet": snippet(r["text_norm"], m.start(), m.end(), args.context)})
                    n += 1
                    if n >= args.max:
                        break
                if n >= args.max:
                    break
            if n == 0:
                results.append({"key": k, "query": q, "pdf_page": None, "snippet": None})
        if args.all_words:
            words = [w.lower() for w in args.all_words]
            n = 0
            for r in recs:
                low = r["text_norm"].lower()
                if all(w in low for w in words):
                    i = low.find(words[0])
                    results.append({"key": k, "query": "ALL: " + " ".join(words), "pdf_page": r["pdf_page"],
                                    "page_label": r.get("page_label"), "section": r.get("section"),
                                    "snippet": snippet(r["text_norm"], i, i + len(words[0]), args.context)})
                    n += 1
                    if n >= args.max:
                        break
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return
    for r in results:
        if r["pdf_page"] is None:
            print(f"[{r['key']}] no hit for {r['query']!r}")
        else:
            label = f" (printed {r['page_label']})" if r.get("page_label") and str(r["page_label"]) != str(r["pdf_page"]) else ""
            sec = f" | {r['section']}" if r.get("section") else ""
            print(f"[{r['key']} PDF p.{r['pdf_page']}{label}{sec}] {r['query']!r}: {r['snippet']}")


if __name__ == "__main__":
    main()
