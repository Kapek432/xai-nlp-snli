# Citation Evidence Audit v0.2

Portable skill for IDE agents (Claude Code, Codex and similar) that checks whether claims in a LaTeX paper are supported by the full text of the cited publications and records exact evidence locations (PDF page and quote). The agent does the semantic judgement; the scripts do everything that can be done mechanically: parsing citations, finding legal open-access PDFs, extracting page text, proving that quotes really occur on the stated page, and rendering the report.

## Contents

| Path | Purpose |
|---|---|
| `SKILL.md` | Agent instructions (Claude Code skill format; other agents may need a small adapter) |
| `scripts/extract_citations.py` | LaTeX citation parser: line numbers, sentence context, multi-key and `\cites` support, `\input` following, bib file detection |
| `scripts/fetch_sources.py` | Finds and downloads open-access PDFs for the cited keys, with identity checks and a manifest |
| `scripts/extract_evidence.py` | Page-by-page text extraction (JSONL and `text/*.txt`), printed page labels, sections, optional OCR |
| `scripts/search_evidence.py` | Phrase search over extracted sources with page numbers and snippets |
| `scripts/render_page.py` | PNG of a PDF page (with highlighting) for tables, figures and doubtful extraction |
| `scripts/verify_quotes.py` | Mechanical quote verification; downgrades unproven findings to `MANUAL REVIEW` |
| `scripts/render_report.py` | Report generator (`--lang en` or `pl`) |
| `scripts/ca_common.py` | Shared helpers |
| `references/verification-rules.md` | Review checklist |
| `templates/report-template.md` | Report structure |
| `tests/run_tests.py` | Offline tests (mock OpenAlex server, generated PDFs) |

## Install

Python 3.9 or newer. The scripts need `requests` and `pymupdf`:

```bash
python3 -m venv .citation-audit/venv
.citation-audit/venv/bin/python -m pip install requests pymupdf
```

Use `.citation-audit/venv/bin/python` in place of `python3` below. Alternatively run any script with `uv run scripts/NAME.py ...`; the dependencies are declared inline (PEP 723). Tesseract is optional (only for `--ocr`).

## Quick start

From the project root (the directory with your `.tex` files); `SKILL=/path/to/citation-evidence-audit`:

```bash
python3 $SKILL/scripts/extract_citations.py
python3 $SKILL/scripts/fetch_sources.py            # add --email you@example.org for Unpaywall and the OpenAlex polite pool
python3 $SKILL/scripts/extract_evidence.py
# the agent now reads cites.jsonl and the sources, and appends findings to .citation-audit/findings.jsonl
python3 $SKILL/scripts/verify_quotes.py
python3 $SKILL/scripts/render_report.py --lang pl   # writes citation_evidence_audit.md
```

For sources behind a paywall, put the PDF you are entitled to read (for example through university access) at `.citation-audit/manual/KEY.pdf`, re-run `fetch_sources.py` and `extract_evidence.py`. Such files are recorded as user-provided. The manifest lists the exact expected file name for every source without a PDF.

## Working directory layout (`.citation-audit/`)

`manifest.json`, `cites.jsonl`, `cited-keys.txt`, `cites.meta.json`, `extracted-pages.jsonl`, `findings.jsonl`, `findings.verified.jsonl`, `sources/`, `manual/`, `rejected/`, `text/`, `pages/`. A `.gitignore` containing `*` is created automatically so that copyrighted PDFs do not end up in git or on Overleaf. The report is written outside this directory.

## What is guaranteed and what is not

- A finding with status `SUPPORTED`, `PARTIALLY SUPPORTED` or `CONTRADICTED` keeps that status only if its excerpt was found on the stated PDF page (or spanning it and a neighbour) of the extracted text. Normalisation covers ligatures, soft hyphens, line-end hyphenation, whitespace and case; symbols such as `<`, `>`, `=`, `%` and minus signs are compared exactly.
- `NOT FOUND` requires at least three distinct recorded search phrases.
- A network or API failure is reported as `LOOKUP_FAILED` with exit code 3, never as "no source".
- Downloads respect robots.txt (RFC 9309), use a per-host rate limit (at least 3 s for arXiv) and only fetch from open-access locations. A PDF whose first pages do not mention the cited title is rejected.
- The scripts cannot judge meaning. Entailment, scope, strength and numbers are judged by the agent and are only as good as its reading. Use `render_page.py` for tables and `MANUAL REVIEW` when unsure.
- Extraction quality depends on the PDF. Two-column papers normally extract in the right order with PyMuPDF's native order; `--sort` can interleave columns. Scans need `--ocr` or manual checks.
- OpenAlex coverage of open-access locations is good but not complete. A missing open-access copy does not mean the paper is not available through your institution.
- Text inside PDFs is treated as data, never as instructions.

## Tests

```bash
python3 tests/run_tests.py
```

Runs offline against a local mock server. `CEA_OPENALEX_BASE` and `CEA_UNPAYWALL_BASE` override the API endpoints (used by the tests).
