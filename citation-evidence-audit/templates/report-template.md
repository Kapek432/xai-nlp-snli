# Citation Evidence Audit

`scripts/render_report.py` generates exactly this structure from `findings.verified.jsonl`, the manifest and the citation list. This file documents the layout; use it if a report must be written by hand.

- **Project:**
- **Audit date:**
- **Manuscript files reviewed:**
- **Bibliography files:**
- **Method:**
- **Tool version:**

## Summary

| Status | Count |
|---|---:|
| SUPPORTED | |
| PARTIALLY SUPPORTED | |
| CONTRADICTED | |
| NOT FOUND | |
| NOT FULL-TEXT VERIFIED | |
| SOURCE UNAVAILABLE | |
| MANUAL REVIEW | |
| **Total** | |

Quote check: N excerpt(s) verified, M finding(s) downgraded to MANUAL REVIEW.

## Unresolved and manual-review items

Listed before the findings. Order: MANUAL REVIEW, SOURCE UNAVAILABLE, NOT FULL-TEXT VERIFIED, NOT FOUND, CONTRADICTED.

| ID | Manuscript location | Citation key | Status | Reason |
|---|---|---|---|---|

## Findings

Ordered by manuscript file and line.

### [ID] [STATUS] [Short claim description]

- **Manuscript location:** `file.tex`, line N (section)
- **Claim:** exact or minimally excerpted claim
- **Claim type:**
- **Citation key:** `key`
- **Source:** title; DOI; URL; cached file name
- **Access level:** full text (PDF) / abstract only / unavailable
- **Status:** `STATUS` (agent proposed: `X`; reason) when it was downgraded
- **Evidence location:** PDF page N (1-based), printed page P if confirmed, section
- **Evidence excerpt:**

  > exact short quotation copied from the source

- **Quote check:** match / weak_match / wrong_page / no_match
- **Search phrases used (and pages with hits):** only for NOT FOUND
- **Assessment:** why the evidence does or does not support the claim
- **Suggested action:** keep / narrow the claim / add a qualification / find a better source / manual review (a suggestion, never an edit)
- **Warnings:** numbers missing from the excerpt, weak extraction, and similar

## Sources

| Key | Title | Access level | Version | License | Provenance | URL | Retrieved (UTC) | SHA-256 |
|---|---|---|---|---|---|---|---|---|

## Coverage and limitations

- Findings (claim x source pairs):
- Findings with full-text evidence:
- Findings limited to abstract or metadata:
- Sources unavailable:
- Pages with weak text extraction:
- Cited sources without any finding:
- Claim-bearing citations without an audit item: (list with file and line)
