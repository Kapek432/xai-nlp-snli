#!/usr/bin/env python3
# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
"""List every citation in a LaTeX project with file, line number and sentence context.

Handles \\cite* variants (natbib, biblatex), \\cites-style multi-cites with per-key notes,
optional arguments such as [p.~5], several keys per citation, \\input/\\include/\\subfile,
comments (% and the comment/verbatim environments) and detects the .bib files in use.

Outputs (under --audit-dir):
  cites.jsonl       one record per citation command
  cited-keys.txt    unique keys of claim-bearing citations (input for fetch_sources.py)
  cites.meta.json   main file, tex files, bib files, counts, warnings
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from ca_common import (
    DEFAULT_AUDIT_DIR,
    TOOL_VERSION,
    AuditPaths,
    setup_stdio,
    write_json_atomic,
    write_jsonl_atomic,
    write_text_atomic,
)

CITE_RE = re.compile(r"\\([A-Za-z]*[Cc]ite[A-Za-z]*)(\*?)")
NON_CLAIM = {"nocite", "citeauthor", "citeyear", "citeyearpar", "citetitle", "citeurl", "citedate", "citeauthor*"}
NOT_CITES = {"citestyle", "bibcite", "citation", "citeset", "citeindextrue", "citeindexfalse", "citepunct",
             "citeform", "citealias", "defcitealias"}
DEF_LINE = re.compile(r"^\s*\\(?:re)?(?:new|provide)?command|^\s*\\def\b|^\s*\\DeclareCiteCommand|^\s*\\let\b")
BLANK_ENVS = re.compile(r"\\begin\{(comment|verbatim|lstlisting)\*?\}")
INCLUDE_RE = re.compile(r"\\(?:input|include|subfile)\s*\{([^}]+)\}")
BIB_RES = (re.compile(r"\\bibliography\s*\{([^}]*)\}"),
           re.compile(r"\\add(?:bib|global)resource\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}"),
           re.compile(r"\\addglobalbib\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}"))
HEADING_RE = re.compile(r"\\(?:chapter|section|subsection|subsubsection|paragraph)\*?\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")
ABBREV = {"al", "e.g", "i.e", "fig", "figs", "eq", "eqs", "sec", "tab", "vs", "cf", "etc", "approx", "no", "dr", "prof",
          "ref", "refs", "resp", "vol", "pp", "p", "ch", "st", "inc", "co", "ltd", "jr", "sr", "mr", "mrs", "ms"}


def strip_comment(line: str) -> str:
    i, n = 0, len(line)
    while i < n:
        c = line[i]
        if c == "\\":
            i += 2
            continue
        if c == "%":
            return line[:i]
        i += 1
    return line


def read_clean(path: Path) -> str:
    """Comment-free text with the original line structure (line numbers stay valid)."""
    out, blank_env = [], None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if blank_env:
            if re.search(r"\\end\{" + blank_env + r"\*?\}", raw):
                blank_env = None
            out.append("")
            continue
        line = strip_comment(raw)
        m = BLANK_ENVS.search(line)
        if m and not re.search(r"\\end\{" + m.group(1) + r"\*?\}", line[m.end():]):
            out.append(line[:m.start()])
            blank_env = m.group(1)
            continue
        out.append(line.rstrip())
    return "\n".join(out)


def read_arg(s: str, i: int):
    """Read a {...} or [...] argument starting at s[i]; returns (content, index_after) or None."""
    n, o = len(s), s[i]
    if o == "{":
        depth, j = 0, i
        while j < n:
            c = s[j]
            if c == "\\":
                j += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return s[i + 1:j], j + 1
            j += 1
        return None
    depth, j = 0, i + 1
    while j < n:
        c = s[j]
        if c == "\\":
            j += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif c == "]" and depth <= 0:
            return s[i + 1:j], j + 1
        j += 1
    return None


_WS_NL = re.compile(r"[ \t]*\n?[ \t]*")


def split_keys(raw: str) -> list:
    return [k.strip() for k in raw.replace("\n", " ").split(",") if k.strip()]


def parse_cite(text: str, m):
    """Parse the arguments after a cite command. Returns dict(keys, pre, post, end) or None."""
    name, n, i = m.group(1), len(text), m.end()
    low = name.lower()
    keys, pre, post = [], [], []
    if low.endswith("cites"):
        while i < n and text[i] == "(":
            j = text.find(")", i)
            if j < 0:
                break
            i = j + 1
        found = False
        while i < n and text[i] in "[{":
            opts = []
            while i < n and text[i] == "[":
                r = read_arg(text, i)
                if not r:
                    break
                opts.append(r[0])
                i = r[1]
            if i < n and text[i] == "{":
                r = read_arg(text, i)
                if not r:
                    break
                keys += split_keys(r[0])
                i, found = r[1], True
                if len(opts) == 1:
                    post.append(opts[0])
                elif len(opts) >= 2:
                    pre.append(opts[0])
                    post.append(opts[1])
            else:
                break
        if not found:
            return None
    else:
        opts = []
        while True:
            j = _WS_NL.match(text, i).end()
            if j < n and text[j] == "[":
                r = read_arg(text, j)
                if not r:
                    return None
                opts.append(r[0])
                i = r[1]
                continue
            break
        j = _WS_NL.match(text, i).end()
        if j >= n or text[j] != "{":
            return None
        r = read_arg(text, j)
        if not r:
            return None
        keys = split_keys(r[0])
        i = r[1]
        if len(opts) == 1:
            post.append(opts[0])
        elif len(opts) >= 2:
            pre.append(opts[0])
            post.append(opts[1])
    if not keys or any(("#" in k or "\\" in k) for k in keys):
        return None
    return {"keys": keys, "pre": " ".join(p for p in pre if p).strip(), "post": " ".join(p for p in post if p).strip(),
            "end": i}


def light_clean(s: str) -> str:
    s = re.sub(r"\\(?:chapter|section|subsection|subsubsection|paragraph|subparagraph)\*?\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}", " ", s)
    s = re.sub(r"\\(?:begin|end)\s*\{[^}]*\}", " ", s)
    s = re.sub(r"\\(?:label|index)\s*\{[^}]*\}", "", s)
    s = re.sub(r"\\(?:eq|c|C|auto|page|v)?ref\s*\{[^}]*\}", "[ref]", s)
    s = re.sub(r"\\(?:emph|textit|textbf|textsc|texttt|textrm|mbox|underline)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("~", " ").replace("\\%", "%").replace("\\&", "&")
    s = re.sub(r"\\\\|\\par\b|\\item\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def split_sentences(par: str):
    """Return list of (start, end) spans of sentences in a paragraph (abbreviation aware)."""
    bounds, start = [], 0
    for m in re.finditer(r"[.!?][\"')\]]*\s+(?=\S)", par):
        before = par[start:m.start() + 1]
        found = re.findall(r"[\w.\-]+\.?$", before)
        raw_tok = found[0].rstrip(".") if found else ""
        if raw_tok.lower() in ABBREV or re.fullmatch(r"[A-Z]", raw_tok) or re.search(r"\b[A-Za-z]\.[A-Za-z]\.$", before):
            continue
        bounds.append((start, m.end()))
        start = m.end()
    bounds.append((start, len(par)))
    return bounds


def find_main(root: Path, audit_root: Path, explicit):
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    cands = []
    for p in sorted(root.rglob("*.tex")):
        if any(part.startswith(".") or part in ("node_modules", "build", "_minted") for part in p.relative_to(root).parts):
            continue
        try:
            if re.search(r"^\s*\\documentclass", read_clean(p), re.M):
                cands.append(p)
        except OSError:
            pass
    if not cands:
        return None
    for pref in ("main.tex", "paper.tex", "thesis.tex", "article.tex", "manuscript.tex"):
        for c in cands:
            if c.name == pref:
                return c
    return cands[0]


def collect_files(main: Path, root: Path):
    order, seen = [], set()

    def visit(p: Path):
        p = p.resolve()
        if p in seen or not p.exists():
            return
        seen.add(p)
        order.append(p)
        for m in INCLUDE_RE.finditer(read_clean(p)):
            name = m.group(1).strip()
            for base in (root, p.parent):
                cand = base / (name if name.endswith(".tex") else name + ".tex")
                if cand.exists():
                    visit(cand)
                    break

    visit(main)
    return order


def find_bibs(text_by_file: dict, root: Path):
    found, missing = [], []
    for text in text_by_file.values():
        for rx in BIB_RES:
            for m in rx.finditer(text):
                for name in split_keys(m.group(1)):
                    p = root / (name if name.endswith(".bib") else name + ".bib")
                    (found if p.exists() else missing).append(str(p.relative_to(root)) if p.exists() else str(p))
    return list(dict.fromkeys(found)), list(dict.fromkeys(missing))


def process_file(path: Path, root: Path, carry_heading: str, counter: list):
    text = read_clean(path)
    doc_start = re.search(r"\\begin\s*\{document\}", text)
    if doc_start:
        text = re.sub(r"[^\n]", " ", text[:doc_start.end()]) + text[doc_start.end():]
    try:
        rel = str(path.relative_to(root.resolve()))
    except ValueError:
        rel = str(path)
    cites, pos = [], 0
    for m in CITE_RE.finditer(text):
        if m.start() < pos or m.group(1).lower() in NOT_CITES:
            continue
        line_start = text.rfind("\n", 0, m.start()) + 1
        if DEF_LINE.match(text[line_start:text.find("\n", m.start()) if text.find("\n", m.start()) >= 0 else len(text)]):
            continue
        parsed = parse_cite(text, m)
        if not parsed:
            continue
        pos = parsed["end"]
        cites.append((m.start(), parsed["end"], m.group(1) + m.group(2), parsed))
    headings = [(h.start(), light_clean(h.group(1))) for h in HEADING_RE.finditer(text)]
    # plain text with [@keys] markers
    plain, marks, cursor = [], [], 0
    plain_len = 0
    for start, end, name, parsed in cites:
        seg = text[cursor:start]
        plain.append(seg)
        plain_len += len(seg)
        marker = "[@" + ",".join(parsed["keys"]) + "]"
        marks.append(plain_len)
        plain.append(marker)
        plain_len += len(marker)
        cursor = end
    plain.append(text[cursor:])
    plain_text = "".join(plain)
    records, heading = [], carry_heading
    for idx, (start, end, name, parsed) in enumerate(cites):
        counter[0] += 1
        hs = [h for off, h in headings if off <= start]
        heading = hs[-1] if hs else carry_heading
        mp = marks[idx]
        ps = plain_text.rfind("\n\n", 0, mp)
        ps = 0 if ps < 0 else ps + 2
        pe = plain_text.find("\n\n", mp)
        pe = len(plain_text) if pe < 0 else pe
        par = plain_text[ps:pe]
        spans = split_sentences(par)
        rel_pos = mp - ps
        si = next((i for i, (a, b) in enumerate(spans) if a <= rel_pos < b), len(spans) - 1)
        sentence = light_clean(par[spans[si][0]:spans[si][1]])
        prev = light_clean(par[spans[si - 1][0]:spans[si - 1][1]]) if si > 0 else ""
        base = name.rstrip("*").lower()
        records.append({
            "id": f"C{counter[0]:03d}", "file": rel, "line": text.count("\n", 0, start) + 1, "command": name,
            "claim_bearing": base not in NON_CLAIM, "keys": parsed["keys"],
            "pre_note": parsed["pre"], "post_note": parsed["post"], "section": heading,
            "sentence": sentence, "prev_sentence": prev,
        })
    last_heading = headings[-1][1] if headings else carry_heading
    return records, text, last_heading


def main():
    setup_stdio()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="project root (default: current directory)")
    ap.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR)
    ap.add_argument("--main", help="main .tex file (default: auto-detect by \\documentclass)")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    paths = AuditPaths(args.audit_dir)
    paths.ensure()

    main_tex = find_main(root, paths.root.resolve(), args.main)
    warnings = []
    if main_tex is None:
        files = [p for p in sorted(root.rglob("*.tex"))
                 if not any(part.startswith(".") for part in p.relative_to(root).parts)]
        if not files:
            ap.error("no .tex files found")
        warnings.append("no file with \\documentclass found; scanning every .tex file")
    else:
        files = collect_files(main_tex, root)
        others = [p for p in sorted(root.rglob("*.tex")) if p.resolve() not in {f.resolve() for f in files}
                  and not any(part.startswith(".") for part in p.relative_to(root).parts)]
        if others:
            warnings.append("tex files not reachable from the main file via \\input/\\include (not scanned): "
                            + ", ".join(str(p.relative_to(root)) for p in others))

    counter, records, texts, heading = [0], [], {}, ""
    for f in files:
        recs, text, heading = process_file(f, root, heading, counter)
        records += recs
        texts[f] = text
    bibs, missing_bibs = find_bibs(texts, root)
    if not bibs:
        bibs = sorted(str(p.relative_to(root)) for p in root.glob("*.bib"))
        if bibs:
            warnings.append("no \\bibliography/\\addbibresource found; using *.bib in the project root")
    if missing_bibs:
        warnings.append("bibliography files referenced but not found: " + ", ".join(missing_bibs))

    claim_keys = sorted({k for r in records if r["claim_bearing"] for k in r["keys"]})
    nocite_keys = sorted({k for r in records if r["command"].lower().rstrip("*") == "nocite" for k in r["keys"]})
    bib_keys = set()
    for b in bibs:
        bib_keys |= set(re.findall(r"@\s*(?!string|comment|preamble)[A-Za-z]+\s*[{(]\s*([^,\s]+)\s*,",
                                   (root / b).read_text(encoding="utf-8", errors="replace"), re.I))
    missing_in_bib = [k for k in claim_keys if bib_keys and k not in bib_keys]
    if missing_in_bib:
        warnings.append("cited keys missing from the bib file(s): " + ", ".join(missing_in_bib))

    write_jsonl_atomic(paths.cites, records)
    write_text_atomic(paths.keys_file, "\n".join(claim_keys) + ("\n" if claim_keys else ""))
    write_json_atomic(paths.cites_meta, {
        "tool_version": TOOL_VERSION, "root": str(root), "main": str(main_tex.relative_to(root)) if main_tex else None,
        "tex_files": [str(f.relative_to(root)) for f in files], "bib_files": bibs, "n_citations": len(records),
        "n_claim_bearing": sum(1 for r in records if r["claim_bearing"]), "n_unique_keys": len(claim_keys),
        "nocite_keys": nocite_keys, "keys_missing_in_bib": missing_in_bib, "warnings": warnings})
    print(f"Main file: {main_tex.relative_to(root) if main_tex else '(none)'}; {len(files)} tex file(s); "
          f"{len(records)} citation(s) ({sum(1 for r in records if r['claim_bearing'])} claim-bearing); "
          f"{len(claim_keys)} unique key(s)")
    print(f"Bib files: {', '.join(bibs) or '(none found)'}")
    for w in warnings:
        print("warning:", w, file=sys.stderr)
    print(f"Wrote {paths.cites}, {paths.keys_file}, {paths.cites_meta}")


if __name__ == "__main__":
    main()
