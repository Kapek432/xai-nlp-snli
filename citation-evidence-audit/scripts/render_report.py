#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
"""Render citation_evidence_audit.md from findings.verified.jsonl, manifest.json and cites.jsonl.

The summary table, the list of items needing attention, the source table and the coverage numbers are
computed, never typed by hand. The report is written outside the audit cache directory.
Labels: --lang en (default) or pl. Status names stay in English on purpose (stable tokens).
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from ca_common import (
    DEFAULT_AUDIT_DIR,
    STATUSES,
    TOOL_VERSION,
    AuditPaths,
    load_json,
    read_jsonl,
    setup_stdio,
    utc_now_iso,
)

ATTENTION = ("MANUAL REVIEW", "SOURCE UNAVAILABLE", "NOT FULL-TEXT VERIFIED", "NOT FOUND", "CONTRADICTED")

L = {
    "en": {
        "title": "Citation Evidence Audit", "project": "Project", "date": "Audit date", "ms_files": "Manuscript files reviewed",
        "bib": "Bibliography files", "method": "Method", "tool": "Tool version", "limits": "Limitations",
        "method_text": "Citations parsed with extract_citations.py; sources fetched as open-access PDFs or supplied by the "
                       "user; page text extracted with PyMuPDF; semantic judgement by the agent; every evidence excerpt "
                       "checked mechanically against the extracted page text with verify_quotes.py.",
        "summary": "Summary", "status": "Status", "count": "Count", "total": "Total",
        "quote_stats": "Quote check: {ok} excerpt(s) verified, {down} finding(s) downgraded to MANUAL REVIEW.",
        "attention": "Unresolved and manual-review items", "none": "None.", "findings": "Findings",
        "loc": "Manuscript location", "claim": "Claim", "ctype": "Claim type", "keys": "Citation key", "source": "Source",
        "access": "Access level", "status_l": "Status", "model_status": "agent proposed", "evloc": "Evidence location",
        "excerpt": "Evidence excerpt", "qc": "Quote check", "terms": "Search phrases used (and pages with hits)",
        "assess": "Assessment", "action": "Suggested action", "warn": "Warnings", "reason": "Reason", "line": "line",
        "sources": "Sources", "key": "Key", "title_c": "Title", "version": "Version", "license": "License",
        "prov": "Provenance", "retrieved": "Retrieved (UTC)", "sha": "SHA-256", "coverage": "Coverage and limitations",
        "c_claims": "Findings (claim x source pairs)", "c_full": "Findings with full-text evidence",
        "c_abs": "Findings limited to abstract or metadata", "c_unav": "Sources unavailable",
        "c_extr": "Pages with weak text extraction", "c_gap": "Claim-bearing citations without an audit item",
        "c_unused": "Cited sources without any finding", "not_audited": "citation {cid} at {loc}: keys {keys}",
        "pdf_page": "PDF page", "printed": "printed page", "section": "section", "unknown": "unknown",
        "full": "full text (PDF)", "abstract": "abstract only", "unavail": "unavailable",
        "outside": "The report must be written outside the audit directory ({d}).",
        "missing": "Verified findings not found: {p}. Run verify_quotes.py first.",
    },
    "pl": {
        "title": "Audyt dowodów cytowań", "project": "Projekt", "date": "Data audytu", "ms_files": "Przejrzane pliki manuskryptu",
        "bib": "Pliki bibliografii", "method": "Metoda", "tool": "Wersja narzędzia", "limits": "Ograniczenia",
        "method_text": "Cytowania sparsowane przez extract_citations.py; źródła pobrane jako PDF-y open access albo dostarczone "
                       "przez użytkownika; tekst stron wyodrębniony PyMuPDF; ocena semantyczna wykonana przez agenta; każdy "
                       "cytat dowodowy sprawdzony mechanicznie względem tekstu strony przez verify_quotes.py.",
        "summary": "Podsumowanie", "status": "Status", "count": "Liczba", "total": "Razem",
        "quote_stats": "Kontrola cytatów: zweryfikowano {ok}, obniżono do MANUAL REVIEW {down}.",
        "attention": "Sprawy nierozstrzygnięte i do ręcznej weryfikacji", "none": "Brak.", "findings": "Ustalenia",
        "loc": "Miejsce w manuskrypcie", "claim": "Teza", "ctype": "Rodzaj tezy", "keys": "Klucz cytowania", "source": "Źródło",
        "access": "Poziom dostępu", "status_l": "Status", "model_status": "propozycja agenta", "evloc": "Lokalizacja dowodu",
        "excerpt": "Cytat dowodowy", "qc": "Kontrola cytatu", "terms": "Użyte frazy wyszukiwania (strony z trafieniami)",
        "assess": "Ocena", "action": "Sugerowane działanie", "warn": "Ostrzeżenia", "reason": "Powód", "line": "linia",
        "sources": "Źródła", "key": "Klucz", "title_c": "Tytuł", "version": "Wersja", "license": "Licencja",
        "prov": "Pochodzenie", "retrieved": "Pobrano (UTC)", "sha": "SHA-256", "coverage": "Pokrycie i ograniczenia",
        "c_claims": "Ustalenia (pary teza x źródło)", "c_full": "Ustalenia z dowodem w pełnym tekście",
        "c_abs": "Ustalenia ograniczone do abstraktu lub metadanych", "c_unav": "Źródła niedostępne",
        "c_extr": "Strony ze słabą ekstrakcją tekstu", "c_gap": "Cytowania bez pozycji audytu",
        "c_unused": "Cytowane źródła bez żadnego ustalenia", "not_audited": "cytowanie {cid} w {loc}: klucze {keys}",
        "pdf_page": "strona PDF", "printed": "strona drukowana", "section": "sekcja", "unknown": "nieznane",
        "full": "pełny tekst (PDF)", "abstract": "tylko abstrakt", "unavail": "niedostępne",
        "outside": "Raport musi powstać poza katalogiem audytu ({d}).",
        "missing": "Brak zweryfikowanych ustaleń: {p}. Najpierw uruchom verify_quotes.py.",
    },
}


def cell(s) -> str:
    return str(s if s is not None else "").replace("|", "\\|").replace("\n", " ")


def short(s: str, n: int = 80) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= n else s[: n - 3].rstrip() + "..."


def quote_block(text: str) -> list:
    return [""] + ["  > " + ln for ln in text.strip().splitlines()] + [""]


def main():
    setup_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR)
    ap.add_argument("--findings", help="default: <audit-dir>/findings.verified.jsonl")
    ap.add_argument("--out", default="citation_evidence_audit.md")
    ap.add_argument("--lang", choices=sorted(L), default="en")
    ap.add_argument("--project", help="project name for the header (default: current directory name)")
    args = ap.parse_args()
    t = L[args.lang]
    paths = AuditPaths(args.audit_dir)
    out = Path(args.out).resolve()
    if paths.root.resolve() in out.parents:
        ap.error(t["outside"].format(d=paths.root))
    fpath = Path(args.findings) if args.findings else paths.verified
    if not fpath.exists():
        ap.error(t["missing"].format(p=fpath))
    findings = [f for _, f in read_jsonl(fpath)]
    manifest = load_json(paths.manifest, {}) or {}
    sources = {s["key"]: s for s in manifest.get("sources", [])}
    meta = load_json(paths.cites_meta, {}) or {}
    cites = [c for _, c in read_jsonl(paths.cites)] if paths.cites.exists() else []
    pages_info = {}
    if paths.extracted.exists():
        for _, r in read_jsonl(paths.extracted):
            if "pdf_page" in r and (r.get("extraction_warning") or r.get("ocr")):
                pages_info.setdefault(r["key"], []).append(r["pdf_page"])

    def natural(text):
        return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(text))]

    def order_key(f):
        return (str(f.get("file") or ""), int(f.get("line") or 0), natural(f.get("id", "")))

    def where(f):
        if not f.get("file"):
            return "-"
        return f"`{f['file']}`" + (f":{f['line']}" if f.get("line") else "")

    findings.sort(key=order_key)
    counts = Counter(f["status"] for f in findings)
    n_ok = sum(1 for f in findings if (f.get("quote_check") or {}).get("result") == "match")
    n_down = sum(1 for f in findings if f.get("downgrade_reason"))

    def access_of(f) -> str:
        if f.get("access_level"):
            return str(f["access_level"])
        s = sources.get(f.get("key"), {})
        return t["full"] if s.get("usable_pdf") else t["unavail"]

    md = [f"# {t['title']}", ""]
    files = meta.get("tex_files") or sorted({f.get("file") for f in findings if f.get("file")})
    md += [f"- **{t['project']}:** {args.project or Path.cwd().name}",
           f"- **{t['date']}:** {utc_now_iso()[:10]}",
           f"- **{t['ms_files']}:** {', '.join('`' + x + '`' for x in files) or '-'}",
           f"- **{t['bib']}:** {', '.join('`' + x + '`' for x in meta.get('bib_files', [])) or '-'}",
           f"- **{t['method']}:** {t['method_text']}",
           f"- **{t['tool']}:** {TOOL_VERSION}", ""]

    md += [f"## {t['summary']}", "", f"| {t['status']} | {t['count']} |", "|---|---:|"]
    md += [f"| {s} | {counts.get(s, 0)} |" for s in STATUSES]
    md += [f"| **{t['total']}** | **{len(findings)}** |", "", t["quote_stats"].format(ok=n_ok, down=n_down), ""]

    attn = [f for f in findings if f["status"] in ATTENTION]
    attn.sort(key=lambda f: (ATTENTION.index(f["status"]),) + order_key(f))
    md += [f"## {t['attention']}", ""]
    if attn:
        md += [f"| ID | {t['loc']} | {t['keys']} | {t['status']} | {t['reason']} |", "|---|---|---|---|---|"]
        for f in attn:
            reason = f.get("downgrade_reason") or short(f.get("assessment", ""), 120)
            if not reason and f.get("search_terms"):
                reason = f"{len(f['search_terms'])} search phrase(s), see finding"
            md.append(f"| {cell(f.get('id'))} | {cell(where(f))} | {cell(f.get('key'))} | "
                      f"{f['status']} | {cell(reason)} |")
    else:
        md.append(t["none"])
    md.append("")

    md += [f"## {t['findings']}", ""]
    for f in findings:
        md += [f"### {f.get('id')} [{f['status']}] {short(f.get('claim', ''), 80)}", ""]
        loc = (f"`{f['file']}`, {t['line']} {f.get('line') or '-'}" if f.get("file") else "-") + \
            (f" ({f['section']})" if f.get("section") else "")
        md += [f"- **{t['loc']}:** {loc}", f"- **{t['claim']}:** {f.get('claim', '')}"]
        if f.get("claim_type"):
            md.append(f"- **{t['ctype']}:** {f['claim_type']}")
        s = sources.get(f.get("key"), {})
        dl = s.get("download") or {}
        src_bits = [s.get("title") or "", ("DOI " + s["doi"]) if s.get("doi") else "", dl.get("url") or s.get("landing_url") or "",
                    Path(dl["path"]).name if dl.get("path") else ""]
        md += [f"- **{t['keys']}:** `{f.get('key')}`",
               f"- **{t['source']}:** {'; '.join(b for b in src_bits if b) or t['unknown']}",
               f"- **{t['access']}:** {access_of(f)}"]
        status_line = f"`{f['status']}`"
        if f.get("model_status") and f["model_status"] != f["status"]:
            status_line += f" ({t['model_status']}: `{f['model_status']}`; {f.get('downgrade_reason')})"
        md.append(f"- **{t['status_l']}:** {status_line}")
        if f.get("pdf_page") is not None:
            ev = f"{t['pdf_page']} {f['pdf_page']}"
            if f.get("printed_page"):
                ev += f", {t['printed']} {f['printed_page']}"
            if f.get("section_in_source") or f.get("source_section"):
                ev += f", {t['section']}: {f.get('section_in_source') or f.get('source_section')}"
            md.append(f"- **{t['evloc']}:** {ev}")
        if f.get("excerpt"):
            md.append(f"- **{t['excerpt']}:**")
            md += quote_block(f["excerpt"])
        qc = f.get("quote_check")
        if qc:
            fp = qc.get("found_pages") or []
            extra = f" ({t['pdf_page']}{'s' if len(fp) > 1 and args.lang == 'en' else ''} {', '.join(map(str, fp))})" if fp else ""
            md.append(f"- **{t['qc']}:** {qc['result']}{extra}")
        if f.get("search_terms"):
            hits = f.get("search_hits") or {}
            md.append(f"- **{t['terms']}:** " + "; ".join(
                f"\"{x}\" ({', '.join(map(str, hits.get(x, []))) or '0'})" for x in f["search_terms"]))
        if f.get("assessment"):
            md.append(f"- **{t['assess']}:** {f['assessment']}")
        if f.get("suggested_action"):
            md.append(f"- **{t['action']}:** {f['suggested_action']}")
        if f.get("warnings"):
            md.append(f"- **{t['warn']}:** " + " | ".join(f["warnings"]))
        md.append("")

    md += [f"## {t['sources']}", "", f"| {t['key']} | {t['title_c']} | {t['access']} | {t['version']} | {t['license']} | "
           f"{t['prov']} | URL | {t['retrieved']} | {t['sha']} |", "|---|---|---|---|---|---|---|---|---|"]
    used = sorted({f.get("key") for f in findings if f.get("key")})
    for k in used:
        s = sources.get(k, {})
        dl = s.get("download") or {}
        md.append("| " + " | ".join(cell(x) for x in (
            k, short(s.get("title", ""), 70), t["full"] if s.get("usable_pdf") else t["unavail"], dl.get("version") or "",
            dl.get("license") or "", dl.get("provenance") or s.get("status", ""), dl.get("url") or s.get("landing_url") or "",
            dl.get("retrieved_at") or "", (dl.get("sha256") or "")[:12])) + " |")
    md.append("")

    audited_cites = set()
    for f in findings:
        ids = f.get("cite_ids") or ([f["cite_id"]] if f.get("cite_id") else [])
        audited_cites.update(ids)
    gaps = [c for c in cites if c.get("claim_bearing") and c["id"] not in audited_cites]
    cited_keys = {k for c in cites if c.get("claim_bearing") for k in c["keys"]}
    unused = sorted(cited_keys - set(used))
    n_full = sum(1 for f in findings if sources.get(f.get("key"), {}).get("usable_pdf")
                 and f["status"] not in ("SOURCE UNAVAILABLE", "NOT FULL-TEXT VERIFIED"))
    n_abs = counts.get("NOT FULL-TEXT VERIFIED", 0)
    unavailable = sorted(k for k in used if not sources.get(k, {}).get("usable_pdf"))
    weak_pages = {k: v for k, v in pages_info.items() if k in used}
    md += [f"## {t['coverage']}", "", f"- {t['c_claims']}: {len(findings)}",
           f"- {t['c_full']}: {n_full}", f"- {t['c_abs']}: {n_abs}",
           f"- {t['c_unav']}: {', '.join(unavailable) or t['none']}",
           f"- {t['c_extr']}: " + ("; ".join(f"{k}: {', '.join(map(str, sorted(v)))}" for k, v in weak_pages.items()) or t["none"]),
           f"- {t['c_unused']}: {', '.join(unused) or t['none']}"]
    if cites:
        md.append(f"- {t['c_gap']}: {len(gaps)}")
        md += [f"  - " + t["not_audited"].format(cid=c["id"], loc=f"`{c['file']}`:{c['line']}", keys=", ".join(c["keys"]))
               for c in gaps]
    else:
        md.append(f"- {t['c_gap']}: {t['unknown']} (cites.jsonl missing)")
    md.append("")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"Report written to {out} ({len(findings)} finding(s); "
          f"{len(gaps)} claim-bearing citation(s) without an audit item)")


if __name__ == "__main__":
    main()
