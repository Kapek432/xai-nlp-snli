#!/usr/bin/env python3
"""Offline tests for citation-evidence-audit (unit tests plus a mock OpenAlex/PDF server).

Run:  python3 tests/run_tests.py        (needs requests and pymupdf)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import pymupdf  # noqa: E402

import ca_common as cc  # noqa: E402
import fetch_sources as fs  # noqa: E402


FONT = next((p for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                         "C:/Windows/Fonts/arial.ttf", "/Library/Fonts/Arial.ttf") if Path(p).exists()), None)


def make_pdf(path, pages):
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 72
        for ln in lines:
            page.insert_text((72, y), ln, fontsize=11, fontname="dejavu", fontfile=FONT)
            y += 16
    doc.save(str(path))
    doc.close()


GOOD_PAGES = [
    ["Good Paper On Widgets", "John Smith and Jane Doe", "Abstract. We study widgets in depth."],
    ["2 Method", "We set the threshold to p < 0.05 for all tests.", "The ex-", "ample dataset contains 1,200 images and a state-of-the-",
     "art baseline is a well-known model.", "The model\u2019s output was stable.", "Results were stable across"],
    ["all random seeds. Accuracy was 91.5% overall.", "Table 1: Overview of results."],
]
OTHER_PAGES = [["Unrelated zebras in the savanna", "A long text about animals that has nothing to do with the cited study at all."]]
ATT_PAGES = [["Attention Is All You Need", "Ashish Vaswani and Noam Shazeer", "The dominant sequence transduction models are based on recurrent networks."]]

MAIN_TEX = r"""\documentclass{article}
\usepackage[backend=biber]{biblatex}
\addbibresource{refs.bib}
\begin{document}
\section{Introduction}
Transformers use attention~\cite{vaswani2017}. Results improved by 2.3\% \citep[p.~5]{good2020,other2021} on the benchmark. % \cite{commented}
\input{sections/method}
\nocite{unused2019}
\end{document}
"""
METHOD_TEX = r"""\subsection{Method}
We follow \textcite{good2020} and use a threshold of $p < 0.05$, e.g. as in \cites[see][12]{good2020}[]{other2021}. The model has 12 layers.\footcite{arxiv2005}

\begin{comment}
\cite{hidden}
\end{comment}
\newcommand{\mycite}[1]{\cite{#1}}
"""
BIB = r"""@string{jnl = {Widget Journal}}
@article{good2020,
  author = {Smith, John and Doe, Jane},
  title = {Good Paper On {W}idgets},
  journal = jnl,
  year = 2020,
  doi = {10.1234/good}
}
@article{other2021,
  author = "Roe, Richard",
  title = "Another Study Of Gadgets",
  year = {2021},
  doi = {10.1234/wrongpdf}
}
@inproceedings{vaswani2017,
  author = {Vaswani, Ashish and Shazeer, Noam},
  title = {Attention Is All You Need},
  year = {2017}
}
@misc{arxiv2005,
  title = {Language Models are Few-Shot Learners},
  eprint = {2005.14165},
  archivePrefix = {arXiv}
}
@article{blocked2022, title = {A Blocked Paper About Robots}, year = {2022}, doi = {10.1234/blocked}}
@article{manual2018, title = {Manually Supplied Paper}, year = {2018}}
@article{nopdf2019, title = {Paywalled Paper About Money}, year = {2019}, doi = {10.1234/nopdf}}
@article{unused2019, title = {Unused}, year = {2019}}
@article{underscore, title = {Underscore DOI}, doi = {10.1000/abc\_def\%2}}
"""


class Handler(BaseHTTPRequestHandler):
    base = ""
    pdfs = {}

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj):
        self._send(200, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        path = unquote(self.path)
        b = Handler.base
        if path == "/robots.txt":
            return self._send(200, b"User-agent: *\nDisallow: /blocked/\n", "text/plain")
        if path.startswith("/pdf/") or path.startswith("/blocked/"):
            name = path.rsplit("/", 1)[1]
            if name == "html.pdf":
                return self._send(200, b"<html>login</html>", "text/html")
            return self._send(200, Handler.pdfs[name], "application/pdf")
        loc = lambda f, v="publishedVersion": {"pdf_url": f"{b}/pdf/{f}", "landing_page_url": b, "version": v,
                                               "license": "cc-by", "source": {"display_name": "Mock Host"}}
        if path.startswith("/works/https://doi.org/"):
            doi = path.split("doi.org/", 1)[1]
            works = {
                "10.1234/good": {"title": "Good Paper On Widgets", "doi": "https://doi.org/10.1234/good",
                                 "authorships": [{"author": {"display_name": "John Smith"}}], "locations": [loc("good.pdf")]},
                "10.1234/wrongpdf": {"title": "Another Study Of Gadgets", "doi": "https://doi.org/10.1234/wrongpdf",
                                     "locations": [loc("other.pdf", "acceptedVersion")]},
                "10.1234/blocked": {"title": "A Blocked Paper About Robots", "locations": [
                    {"pdf_url": f"{b}/blocked/x.pdf", "version": "publishedVersion"}]},
                "10.1234/nopdf": {"title": "Paywalled Paper About Money", "locations": []},
            }
            return self._json(works[doi]) if doi in works else self._send(404, b"{}", "application/json")
        if path.startswith("/works?"):
            if "Attention" in path:
                return self._json({"results": [
                    {"title": "Attention is all you need", "authorships": [{"author": {"display_name": "Ashish Vaswani"}}],
                     "locations": [loc("att.pdf", "submittedVersion")]},
                    {"title": "Attention", "authorships": [], "locations": [loc("other.pdf")]}]})
            return self._json({"results": []})
        self._send(404, b"{}", "application/json")


class MockServer:
    def __enter__(self):
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Handler.base = f"http://127.0.0.1:{self.srv.server_port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        return Handler.base

    def __exit__(self, *a):
        self.srv.shutdown()


def run(script, *args, cwd, env=None, check=True):
    e = dict(os.environ)
    e["NO_PROXY"] = e["no_proxy"] = "127.0.0.1,localhost"
    e.update(env or {})
    p = subprocess.run([sys.executable, str(SCRIPTS / script), *args], cwd=cwd, env=e, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise AssertionError(f"{script} exited {p.returncode}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


def jl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


class UnitTests(unittest.TestCase):
    def test_safe_key_distinct(self):
        self.assertEqual(cc.safe_key("good2020"), "good2020")
        self.assertNotEqual(cc.safe_key("a:b"), cc.safe_key("a_b"))
        self.assertEqual(cc.safe_key("a_b"), "a_b")

    def test_normalisation_keeps_symbols(self):
        a = cc.squash(cc.normalize_text("p < 0.05"), "strict")
        b = cc.squash(cc.normalize_text("p > 0.05"), "strict")
        self.assertNotEqual(a, b)
        self.assertNotEqual(cc.squash("-0.5", "weak"), cc.squash("0.5", "weak"))
        self.assertEqual(cc.squash("well\u2013known", "weak"), cc.squash("well-known", "weak"))
        self.assertEqual(cc.normalize_text("exam\u00ad\nple \ufb01ne"), "example fine")
        self.assertEqual(cc.normalize_text("state-of-the-\nart", False), "state-of-the- art")

    def test_bib_parser(self):
        entries = {e["key"]: e for e in fs.parse_bib_text(BIB)}
        self.assertEqual(entries["good2020"]["journal"], "Widget Journal")
        self.assertEqual(entries["good2020"]["title"], "Good Paper On Widgets")
        self.assertEqual(entries["underscore"]["doi"], "10.1000/abc_def%2")
        self.assertEqual(fs.doi_from(entries["underscore"]), "10.1000/abc_def%2")
        self.assertEqual(fs.arxiv_id(entries["arxiv2005"]), "2005.14165")
        self.assertEqual(entries["other2021"]["author"], "Roe, Richard")
        self.assertNotIn("comment", entries)

    def test_arxiv_variants(self):
        self.assertEqual(fs.arxiv_id({"url": "https://arxiv.org/abs/1706.03762v5"}), "1706.03762v5")
        self.assertEqual(fs.arxiv_id({"url": "https://arxiv.org/pdf/1706.03762.pdf"}), "1706.03762")
        self.assertEqual(fs.arxiv_id({}, "10.48550/arxiv.1706.03762"), "1706.03762")
        self.assertEqual(fs.arxiv_id({"journal": "arXiv preprint arXiv:2005.14165"}), "2005.14165")
        self.assertEqual(fs.arxiv_id({"eprint": "hep-th/9901001", "archiveprefix": "arXiv"}), "hep-th/9901001")
        self.assertEqual(fs.arxiv_id({"title": "x"}), "")

    def test_title_matching(self):
        self.assertTrue(fs.same_work("Attention Is All You Need", "Attention is all you need"))
        self.assertFalse(fs.same_work("Attention Is All You Need", "Attention"))
        self.assertFalse(fs.same_work("Attention Is All You Need", ""))
        self.assertEqual(fs.first_author_family("Vaswani, Ashish and Shazeer, Noam"), "vaswani")
        self.assertEqual(fs.first_author_family("Ashish Vaswani and Noam Shazeer"), "vaswani")


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.proj = Path(cls.tmp.name)
        (cls.proj / "sections").mkdir()
        (cls.proj / "main.tex").write_text(MAIN_TEX, encoding="utf-8")
        (cls.proj / "sections" / "method.tex").write_text(METHOD_TEX, encoding="utf-8")
        (cls.proj / "refs.bib").write_text(BIB, encoding="utf-8")
        pdfdir = cls.proj / "_pdfs"
        pdfdir.mkdir()
        for name, pages in (("good.pdf", GOOD_PAGES), ("other.pdf", OTHER_PAGES), ("att.pdf", ATT_PAGES)):
            make_pdf(pdfdir / name, pages)
            Handler.pdfs[name] = (pdfdir / name).read_bytes()
        Handler.pdfs["x.pdf"] = Handler.pdfs["good.pdf"]
        cls.audit = ".citation-audit"

    @classmethod
    def tearDownClass(cls):
        if os.environ.get("CEA_KEEP"):
            import shutil
            shutil.copytree(cls.proj, os.environ["CEA_KEEP"], dirs_exist_ok=True)
        cls.tmp.cleanup()

    def a(self, *p):
        return self.proj / self.audit / Path(*p)

    def test_1_extract_citations(self):
        run("extract_citations.py", cwd=self.proj)
        recs = jl(self.a("cites.jsonl"))
        self.assertEqual(len(recs), 6, [r["keys"] for r in recs])
        r = recs[0]
        self.assertEqual((r["file"], r["line"], r["keys"], r["section"]), ("main.tex", 6, ["vaswani2017"], "Introduction"))
        self.assertIn("Transformers use attention", r["sentence"])
        self.assertEqual(recs[1]["keys"], ["good2020", "other2021"])
        self.assertEqual(recs[1]["post_note"], "p.~5")
        self.assertNotIn("commented", recs[1]["sentence"])
        self.assertEqual(recs[1]["prev_sentence"].startswith("Transformers"), True)
        self.assertFalse(recs[2]["claim_bearing"])
        self.assertEqual((recs[3]["file"], recs[3]["line"], recs[3]["section"]), (os.path.join("sections", "method.tex"), 2, "Method"))
        self.assertEqual(recs[4]["keys"], ["good2020", "other2021"])
        self.assertEqual(recs[4]["pre_note"], "see")
        self.assertIn("e.g. as in", recs[4]["sentence"])
        self.assertEqual(recs[5]["keys"], ["arxiv2005"])
        self.assertIn("12 layers", recs[5]["sentence"])
        keys = self.a("cited-keys.txt").read_text().split()
        self.assertEqual(sorted(keys), ["arxiv2005", "good2020", "other2021", "vaswani2017"])
        meta = json.loads(self.a("cites.meta.json").read_text())
        self.assertEqual(meta["bib_files"], ["refs.bib"])
        self.assertEqual(meta["nocite_keys"], ["unused2019"])
        self.assertTrue((self.a(".gitignore")).exists())

    def test_2_fetch_and_extract(self):
        shutil_pdf = self.proj / "_pdfs" / "att.pdf"
        (self.a("manual")).mkdir(parents=True, exist_ok=True)
        (self.a("manual", "manual2018.pdf")).write_bytes(shutil_pdf.read_bytes())
        keys = "good2020,other2021,vaswani2017,blocked2022,manual2018,nopdf2019"
        with MockServer() as base:
            p = run("fetch_sources.py", "--keys", keys, "--sleep", "0", "--retries", "1", cwd=self.proj,
                    env={"CEA_OPENALEX_BASE": base})
        man = json.loads(self.a("manifest.json").read_text())
        st = {s["key"]: s for s in man["sources"]}
        self.assertEqual(st["good2020"]["status"], "PDF_DOWNLOADED", p.stdout)
        self.assertEqual(st["good2020"]["download"]["version"], "publishedVersion")
        self.assertEqual(st["good2020"]["download"]["license"], "cc-by")
        self.assertTrue(st["good2020"]["download"]["retrieved_at"].endswith("Z"))
        self.assertEqual(st["good2020"]["author_match"], True)
        self.assertEqual(st["other2021"]["status"], "DOWNLOAD_FAILED")
        self.assertIn("does not look like the cited work", st["other2021"]["pdf_candidates"][0]["download_error"])
        self.assertTrue(any(self.a("rejected").glob("*.pdf")))
        self.assertEqual(st["vaswani2017"]["status"], "PDF_DOWNLOADED")
        self.assertEqual(st["blocked2022"]["status"], "DOWNLOAD_FAILED")
        self.assertIn("robots", st["blocked2022"]["pdf_candidates"][0]["download_error"])
        self.assertEqual(st["manual2018"]["status"], "PDF_MANUAL")
        self.assertEqual(st["manual2018"]["download"]["provenance"], "user-provided (manual/)")
        self.assertEqual(st["nopdf2019"]["status"], "NO_OPEN_ACCESS_PDF_FOUND")
        # second run: cached results are reused, retrieved_at preserved
        before = st["good2020"]["download"]["retrieved_at"]
        with MockServer() as base:
            run("fetch_sources.py", "--keys", keys, "--sleep", "0", "--retries", "1", cwd=self.proj, env={"CEA_OPENALEX_BASE": base})
        man2 = json.loads(self.a("manifest.json").read_text())
        st2 = {s["key"]: s for s in man2["sources"]}
        self.assertEqual(st2["good2020"]["download"]["retrieved_at"], before)
        # extraction
        run("extract_evidence.py", cwd=self.proj)
        pages = jl(self.a("extracted-pages.jsonl"))
        by_key = {}
        for r in pages:
            by_key.setdefault(r["key"], []).append(r)
        self.assertEqual(len(by_key["good2020"]), 3)
        self.assertEqual(by_key["good2020"][1]["pdf_page"], 2)
        self.assertIn("text_norm", by_key["good2020"][0])
        self.assertIn("example dataset", by_key["good2020"][1]["text_norm"])
        self.assertIn("manual2018", by_key)
        self.assertNotIn("other2021", by_key)
        txt = next(self.a("text").glob("good2020__*.txt")).read_text()
        self.assertIn("=== PDF PAGE 2 ===", txt)

    def test_3_verify_search_report(self):
        if not self.a("extracted-pages.jsonl").exists():
            self.skipTest("depends on test_2")
        base = {"key": "good2020", "claim": "c"}
        F = [
            {**base, "id": "F1", "status": "SUPPORTED", "pdf_page": 2, "excerpt": "threshold to p < 0.05 for all tests", "cite_id": "C002"},
            {**base, "id": "F2", "status": "SUPPORTED", "pdf_page": 2, "excerpt": "threshold to p > 0.05 for all tests"},
            {**base, "id": "F3", "status": "SUPPORTED", "pdf_page": 2, "excerpt": "The example dataset contains 1,200 images"},
            {**base, "id": "F3b", "status": "SUPPORTED", "pdf_page": 2, "excerpt": "a state-of-the-art baseline is a well-known model"},
            {**base, "id": "F4", "status": "SUPPORTED", "pdf_page": 2, "excerpt": "The model's output was stable"},
            {**base, "id": "F5", "status": "SUPPORTED", "pdf_page": 2, "excerpt": "Results were stable across all random seeds"},
            {**base, "id": "F6", "status": "SUPPORTED", "pdf_page": 1, "excerpt": "Results were stable across all random seeds"},
            {**base, "id": "F7", "status": "SUPPORTED", "pdf_page": 3, "excerpt": "Accuracy was 91.5% overall", "claim": "accuracy of 92.5%"},
            {**base, "id": "F8", "status": "NOT FOUND", "search_terms": ["a", "b"]},
            {**base, "id": "F9", "status": "NOT FOUND", "search_terms": ["quantum entanglement", "zebra", "widgets"]},
            {"id": "F10", "key": "nokey", "claim": "c", "status": "SUPPORTED", "pdf_page": 1, "excerpt": "some long enough excerpt text here"},
            {**base, "id": "F11", "status": "SUPPORTED", "pdf_page": 2, "excerpt": "threshold to p < 0.05 [...] for all tests"},
            {**base, "id": "F12", "status": "SUPPORTED", "pdf_page": 2, "excerpt": "p < 0.05"},
            {**base, "id": "F13", "status": "MAYBE"},
            {**base, "id": "F1", "status": "SUPPORTED", "pdf_page": 2, "excerpt": "threshold to p < 0.05 for all tests", "cite_id": "C002"},
            {**base, "id": "F14", "status": "PARTIALLY SUPPORTED", "pdf_page": 3, "excerpt": "Accuracy was 91.5% overall", "cite_id": "C003"},
        ]
        self.a("findings.jsonl").write_text("\n".join(json.dumps(f) for f in F) + "\n", encoding="utf-8")
        run("verify_quotes.py", cwd=self.proj)
        v = {r["id"]: r for r in jl(self.a("findings.verified.jsonl"))}
        self.assertEqual(len(v), 15)
        self.assertEqual(v["F3b"]["quote_check"]["result"], "match")
        self.assertEqual(v["F1"]["status"], "SUPPORTED")
        self.assertEqual(v["F1"]["quote_check"]["result"], "match")
        self.assertEqual(v["F2"]["status"], "MANUAL REVIEW")
        self.assertEqual(v["F2"]["quote_check"]["result"], "no_match")
        self.assertEqual(v["F3"]["quote_check"]["result"], "match")
        self.assertEqual(v["F4"]["quote_check"]["result"], "weak_match")
        self.assertEqual(v["F4"]["status"], "MANUAL REVIEW")
        self.assertEqual(v["F5"]["quote_check"]["result"], "match")
        self.assertEqual(v["F5"]["quote_check"]["found_pages"], [2, 3])
        self.assertEqual(v["F6"]["quote_check"]["result"], "wrong_page")
        self.assertEqual(v["F6"]["suggested_pdf_page"], 2)
        self.assertEqual(v["F7"]["status"], "SUPPORTED")
        self.assertTrue(any("92.5" in w for w in v["F7"]["warnings"]))
        self.assertEqual(v["F8"]["status"], "MANUAL REVIEW")
        self.assertEqual(v["F9"]["status"], "NOT FOUND")
        self.assertEqual(v["F9"]["search_hits"]["widgets"], [1])
        self.assertEqual(v["F9"]["search_hits"]["zebra"], [])
        self.assertEqual(v["F10"]["quote_check"]["result"], "no_source_text")
        self.assertEqual(v["F11"]["quote_check"]["result"], "match")
        self.assertEqual(v["F12"]["quote_check"]["result"], "too_short")
        self.assertEqual(v["F13"]["status"], "MANUAL REVIEW")
        run("verify_quotes.py", "--accept-weak", "--output", str(self.a("weak.jsonl")), cwd=self.proj)
        vw = {r["id"]: r for r in jl(self.a("weak.jsonl"))}
        self.assertEqual(vw["F4"]["status"], "SUPPORTED")
        self.assertEqual(run("verify_quotes.py", "--strict", cwd=self.proj, check=False).returncode, 1)

        s = run("search_evidence.py", "--key", "good2020", "--query", "Results were stable", cwd=self.proj).stdout
        self.assertIn("PDF p.2", s)
        s = run("search_evidence.py", "--key", "good2020", "--query", "state of the art", cwd=self.proj).stdout
        self.assertIn("no hit", s)
        s = run("search_evidence.py", "--key", "good2020", "--query", "the example dataset", cwd=self.proj).stdout
        self.assertIn("PDF p.2", s)
        self.assertIn("good2020", run("search_evidence.py", "--list", cwd=self.proj).stdout)

        out = run("render_page.py", "--key", "good2020", "--page", "3", "--find", "91.5", cwd=self.proj).stdout
        self.assertIn("1 occurrence", out)
        self.assertTrue(self.a("pages", "good2020_p3.png").exists())

        run("render_report.py", "--out", str(self.proj / "report.md"), cwd=self.proj)
        rep = (self.proj / "report.md").read_text(encoding="utf-8")
        self.assertIn("## Unresolved and manual-review items", rep)
        self.assertIn("| MANUAL REVIEW | 7 |", rep)
        self.assertIn("| **Total** | **15** |", rep)
        self.assertIn("  > threshold to p < 0.05 for all tests", rep)
        self.assertIn("Claim-bearing citations without an audit item", rep)
        self.assertNotIn("\u2014", rep)
        run("render_report.py", "--lang", "pl", "--out", str(self.proj / "raport.md"), cwd=self.proj)
        self.assertIn("Podsumowanie", (self.proj / "raport.md").read_text(encoding="utf-8"))
        bad = run("render_report.py", "--out", str(self.a("inside.md")), cwd=self.proj, check=False)
        self.assertNotEqual(bad.returncode, 0)

    def test_4_network_failure_is_not_missing_source(self):
        proj = Path(tempfile.mkdtemp())
        (proj / "refs.bib").write_text(BIB, encoding="utf-8")
        p = run("fetch_sources.py", "--bib", "refs.bib", "--keys", "good2020,other2021,vaswani2017,nopdf2019",
                "--sleep", "0", "--retries", "1", cwd=proj, env={"CEA_OPENALEX_BASE": "http://127.0.0.1:9"}, check=False)
        self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
        man = json.loads((proj / ".citation-audit" / "manifest.json").read_text())
        self.assertEqual(man["sources"][0]["status"], "LOOKUP_FAILED")
        self.assertIn("network", man["sources"][0]["lookup_errors"][0])
        self.assertEqual(len(man["sources"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
