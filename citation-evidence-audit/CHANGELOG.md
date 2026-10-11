# Changelog

## 0.2.0

New tools

- `extract_citations.py`: parses `\cite*` variants, `\cites`, optional arguments, several keys, `\input`/`\include`, comments; reports line numbers, sections and sentence context; detects bib files; writes the list of cited keys.
- `verify_quotes.py`: proves that each excerpt occurs on the stated page; downgrades unproven findings to `MANUAL REVIEW`; checks the `NOT FOUND` search record; warns about numbers missing from excerpts.
- `search_evidence.py`, `render_page.py`: phrase search with page numbers, and page images with highlighting.
- `render_report.py`: computed summary, attention list, source table and coverage; English or Polish labels.
- `ca_common.py`: shared normalisation, paths, atomic writes.

`fetch_sources.py`

- arXiv ids from `eprint`/`archivePrefix`, `journal`/`note` fields, URLs and `10.48550/arXiv.*` DOIs.
- DOI, URL and eprint fields are unescaped (`\_`, `\%`) instead of stripped of TeX.
- Safer identity: DOI results are compared with the bib title; title search requires a similarity threshold and a first-author match; empty titles no longer match anything; the downloaded PDF is checked against the cited title.
- Network and API errors give `LOOKUP_FAILED` and exit code 3; early stop after repeated network failures; 429/5xx handling with `Retry-After`.
- Manifest is written after every entry, merged with earlier runs, and records `retrieved_at` (UTC), version, license, host, provenance and SHA-256.
- robots.txt is honoured; per-host rate limiting (arXiv at least 3 s); `--email` enables Unpaywall and the OpenAlex polite pool (never taken from anywhere else).
- `manual/KEY.pdf` and BibTeX `file` fields for PDFs you supply yourself; published versions preferred over preprints.
- Only cited keys are processed; multiple bib files; `@string` macros; robust field parser (the old quote toggling and `finditer` over the whole body are gone); Python 3.9 compatible; UTF-8 safe console output.

`extract_evidence.py`

- Native reading order by default (`--sort` is opt-in), `text_norm`, printed page labels, section from the PDF outline, key from the manifest, SHA-256 check, encrypted-PDF detection, optional `--ocr`, `text/*.txt` with page markers, `pymupdf` import with a guard against the unrelated `fitz` package.

Documentation

- SKILL.md: script paths and commands, environment (venv or `uv run`), source-as-data rule, unambiguous no-edit rule, definition of a reasonable `NOT FOUND` search, findings format, claim types, language handling, resumable batches and optional subagents.
- Report: attention items are listed first (as in SKILL.md), quotes render as block quotes, source version/license/retrieval time/hash included.
