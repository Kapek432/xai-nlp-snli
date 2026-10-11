#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["pymupdf"]
# ///
"""Render one PDF page to a PNG so tables, figures, equations and bad extractions can be checked by eye.

Example:
  render_page.py --key vaswani2017 --page 8 --dpi 150
  render_page.py --key vaswani2017 --page 8 --find "28.4" --clip-to-hit

Prints the PNG path; open it with an image-capable viewer (e.g. the Read tool). --find highlights
every occurrence of a phrase on the page and prints how many were found.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ca_common import DEFAULT_AUDIT_DIR, AuditPaths, import_pymupdf, read_jsonl, safe_key, setup_stdio


def pdf_for_key(paths: AuditPaths, key: str):
    if paths.extracted.exists():
        for _, r in read_jsonl(paths.extracted):
            if r.get("key") == key and r.get("file"):
                return Path(r["file"])
    for d in (paths.manual, paths.sources):
        for pat in (f"{safe_key(key)}.pdf", f"{safe_key(key)}__*.pdf"):
            hits = sorted(d.glob(pat))
            if hits:
                return hits[0]
    return None


def main():
    setup_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR)
    ap.add_argument("--key", help="BibTeX key")
    ap.add_argument("--pdf", help="PDF path (instead of --key)")
    ap.add_argument("--page", type=int, required=True, help="1-based PDF page")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--find", help="phrase to highlight on the page")
    ap.add_argument("--clip-to-hit", action="store_true", help="with --find: render only the region around the first hit")
    ap.add_argument("--out", help="output PNG path")
    args = ap.parse_args()
    mod = import_pymupdf()
    paths = AuditPaths(args.audit_dir)
    pdf = Path(args.pdf) if args.pdf else (pdf_for_key(paths, args.key) if args.key else None)
    if not pdf or not pdf.exists():
        ap.error("PDF not found; give --key (after extract_evidence.py) or --pdf")
    with mod.open(str(pdf)) as doc:
        if not 1 <= args.page <= doc.page_count:
            ap.error(f"page must be 1..{doc.page_count}")
        page = doc[args.page - 1]
        clip, hits = None, []
        if args.find:
            hits = page.search_for(args.find)
            for r in hits:
                page.add_highlight_annot(r)
            if hits and args.clip_to_hit:
                r = hits[0]
                clip = mod.Rect(0, max(0, r.y0 - 120), page.rect.width, min(page.rect.height, r.y1 + 120))
        pix = page.get_pixmap(dpi=args.dpi, clip=clip)
        name = f"{safe_key(args.key) if args.key else pdf.stem}_p{args.page}.png"
        out = Path(args.out) if args.out else paths.pages_png / name
        out.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(out))
    if args.find:
        print(f"{len(hits)} occurrence(s) of {args.find!r} highlighted on page {args.page}")
    print(out)


if __name__ == "__main__":
    main()
