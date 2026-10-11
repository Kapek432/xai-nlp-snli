#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = ["pymupdf"]
# ///
"""Extract PDF text page by page (1-based PDF page indices) for quote verification and search.

Reads PDFs from <audit-dir>/sources and <audit-dir>/manual, maps every file to its BibTeX key via
manifest.json and writes:
  extracted-pages.jsonl   one record per page (raw text, normalised text, printed page label, section)
  text/<pdf-stem>.txt     the same text with '=== PDF PAGE n ===' markers, convenient for Grep/Read

Reading order is PyMuPDF's native order (usually correct for two-column papers). --sort re-sorts
blocks by position, which can interleave columns; use it only for odd layouts and re-check quotes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ca_common import (
    DEFAULT_AUDIT_DIR,
    TOOL_VERSION,
    AuditPaths,
    import_pymupdf,
    load_json,
    normalize_text,
    safe_key,
    setup_stdio,
    sha256_file,
    write_jsonl_atomic,
    write_text_atomic,
)


def build_key_map(paths: AuditPaths):
    manifest = load_json(paths.manifest, {}) or {}
    by_path, by_safe = {}, {}
    for s in manifest.get("sources", []):
        by_safe[s.get("safe_key") or safe_key(s["key"])] = s["key"]
        dl = s.get("download") or {}
        if dl.get("path"):
            try:
                by_path[str(Path(dl["path"]).resolve())] = (s["key"], dl)
            except OSError:
                pass
    return by_path, by_safe


def key_for(pdf: Path, by_path: dict, by_safe: dict, warnings: list):
    hit = by_path.get(str(pdf.resolve()))
    if hit:
        return hit[0], hit[1]
    stem = pdf.stem
    sk = stem.split("__")[0] if "__" in stem else stem
    if sk in by_safe:
        return by_safe[sk], None
    warnings.append(f"{pdf.name}: not in manifest, using '{sk}' as the key")
    return sk, None


def main():
    setup_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR)
    ap.add_argument("--input-dir", nargs="+", help="PDF directories (default: <audit-dir>/sources and <audit-dir>/manual)")
    ap.add_argument("--output", help="JSONL output (default: <audit-dir>/extracted-pages.jsonl)")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--sort", action="store_true", help="sort text blocks by position (may interleave columns)")
    ap.add_argument("--ocr", action="store_true", help="OCR pages with almost no text layer (needs Tesseract)")
    ap.add_argument("--ocr-lang", default="eng")
    ap.add_argument("--only-key", action="append", help="process only PDFs of this key (repeatable)")
    args = ap.parse_args()

    mod = import_pymupdf()
    paths = AuditPaths(args.audit_dir)
    paths.ensure()
    roots = [Path(d) for d in (args.input_dir or [paths.sources, paths.manual])]
    out = Path(args.output) if args.output else paths.extracted
    by_path, by_safe = build_key_map(paths)

    files = []
    for r in roots:
        if r.exists():
            files += sorted(r.rglob("*.pdf") if args.recursive else r.glob("*.pdf"))
    warnings, records, n_pages, n_pdfs, ocr_warned = [], [], 0, 0, False
    for pdf in files:
        key, dl = key_for(pdf, by_path, by_safe, warnings)
        if args.only_key and key not in args.only_key:
            continue
        try:
            digest = sha256_file(pdf)
            doc = mod.open(str(pdf))
            if doc.needs_pass and not doc.authenticate(""):
                records.append({"key": key, "file": str(pdf), "error": "ENCRYPTED: PDF needs a password"})
                warnings.append(f"{pdf.name}: encrypted PDF, skipped")
                continue
            file_warn = []
            if dl and dl.get("sha256") and dl["sha256"] != digest:
                file_warn.append("SHA256_DIFFERS_FROM_MANIFEST")
            meta = doc.metadata or {}
            try:
                toc = doc.get_toc(simple=True)
            except Exception:
                toc = []
            lines = []
            for idx, page in enumerate(doc, start=1):
                text, page_warn, used_ocr = page.get_text("text", sort=args.sort), list(file_warn), False
                if len(text.strip()) < 80:
                    page_warn.append("LOW_TEXT_OR_POSSIBLE_SCAN")
                    if args.ocr:
                        try:
                            tp = page.get_textpage_ocr(language=args.ocr_lang, dpi=200, full=True)
                            ocr_text = page.get_text("text", textpage=tp)
                            if len(ocr_text.strip()) > len(text.strip()):
                                text, used_ocr = ocr_text, True
                                page_warn.append("OCR_TEXT_VERIFY_VISUALLY")
                        except Exception as e:
                            if not ocr_warned:
                                warnings.append(f"OCR unavailable ({type(e).__name__}); install Tesseract or drop --ocr")
                                ocr_warned = True
                try:
                    label = page.get_label() or None
                except Exception:
                    label = None
                section = None
                for lvl, title, pg in toc:
                    if pg <= idx:
                        section = title
                records.append({
                    "key": key, "file": str(pdf), "sha256": digest, "pdf_page": idx, "page_label": label,
                    "page_count": len(doc), "section": section, "metadata_title": meta.get("title") or None,
                    "text_chars": len(text), "ocr": used_ocr, "warnings": page_warn,
                    "extraction_warning": "LOW_TEXT_OR_POSSIBLE_SCAN" if "LOW_TEXT_OR_POSSIBLE_SCAN" in page_warn else None,
                    "text": text, "text_norm": normalize_text(text),
                })
                lines.append(f"=== PDF PAGE {idx} ===\n{text.rstrip()}\n")
                n_pages += 1
            doc.close()
            write_text_atomic(paths.text / f"{pdf.stem}.txt", "\n".join(lines))
            n_pdfs += 1
        except Exception as e:
            records.append({"key": key, "file": str(pdf), "error": f"{type(e).__name__}: {e}"})
            warnings.append(f"{pdf.name}: extraction failed ({e})")

    write_jsonl_atomic(out, records)
    low = sum(1 for r in records if r.get("extraction_warning"))
    print(f"Extracted {n_pages} page record(s) from {n_pdfs} PDF(s) to {out} (pymupdf {getattr(mod, 'version', ('?',))[0]}, tool {TOOL_VERSION})")
    print(f"Text files with page markers: {paths.text}/")
    print("pdf_page is the 1-based PDF page index; page_label is the printed label when the PDF defines one.")
    if low:
        print(f"warning: {low} page(s) with little or no text (scan?). Use --ocr or inspect with render_page.py.", file=sys.stderr)
    for w in warnings:
        print("warning:", w, file=sys.stderr)


if __name__ == "__main__":
    main()
