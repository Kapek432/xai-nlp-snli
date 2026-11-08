"""Verify complete SST-2 publications and export matched-cohort scientific figures."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.archives import verified_archive, write_archive
from common.runs import _write_json, fingerprint_files
from eval.explanation_store import digest
from eval.xai_figure_data import fingerprint, load_sst2_jobs, matched_analysis, read_bound_sources
from eval.xai_plotting import render_figures


def main(argv=None):
    """Create data, figures and a checksummed ZIP without model or GPU execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verification", type=Path, default=ROOT / "results/sst2_xai_statistics_verification.json"
    )
    args = parser.parse_args(argv)
    statistics, imported, sources = read_bound_sources(ROOT, args.verification.resolve())
    print("Weryfikacja 39 opublikowanych jobów SST-2...", flush=True)
    jobs = load_sst2_jobs(ROOT, statistics, imported)
    inputs = {}
    for job in jobs:
        for path, info in job.inputs.items():
            key = str(path.relative_to(ROOT))
            if statistics["context"]["inputs"].get(key) != info:
                raise ValueError("Publication inputs differ from the bound original analysis")
            if key in inputs and inputs[key] != info:
                raise ValueError("Source publication changed between reads")
            inputs[key] = info
    options = {
        "n_resamples": statistics["n_resamples"],
        "confidence": statistics["confidence"],
        "seed": statistics["bootstrap_seed"],
    }
    if options != {"n_resamples": 1000, "confidence": 0.95, "seed": 42}:
        raise ValueError("Expected frozen bootstrap configuration: 1000 resamples, 95%, seed42")
    print("Wspólne 250 ID: bootstrap warunkowy bez poolingu seedów...", flush=True)
    report = matched_analysis(jobs, **options)
    if len(report["jobs"]) != 39 or len(report["comparisons"]) != 30:
        raise ValueError("Incomplete research condition/contrast matrix")
    if fingerprint_files([ROOT / name for name in inputs], ROOT) != inputs:
        raise ValueError("Published artifacts changed while computing figure data")
    implementation = fingerprint_files(
        [
            ROOT / name
            for name in (
                "eval/xai_figure_data.py",
                "eval/xai_plotting.py",
                "eval/explanation_statistics.py",
                "eval/published_jobs.py",
                "eval/bootstrap.py",
                "scripts/plot_xai_results.py",
            )
        ],
        ROOT,
    )
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "matplotlib")}
    context = {
        "sources": sources,
        "implementation": implementation,
        "versions": versions,
        "common_ids_sha256": report["common_ids_sha256"],
        "bootstrap": options,
        "publication_input_inventory_sha256": digest(inputs),
    }
    analysis_id = "sst2-common250--" + digest(context)
    data_directory = ROOT / "results/statistics" / analysis_id
    figure_directory = ROOT / "results/figures" / analysis_id
    data_directory.mkdir(parents=True, exist_ok=True)
    figure_directory.mkdir(parents=True, exist_ok=True)
    report.update(
        analysis_id=analysis_id, source_analysis_id=statistics["analysis_id"], context=context
    )
    json.dumps(report, allow_nan=False)
    _write_json(data_directory / "statistics.json", report)
    _write_json(figure_directory / "statistics.json", report)
    print("Renderowanie 9 figur PNG/PDF...", flush=True)
    figures = render_figures(report, imported, figure_directory)
    captions = [
        "# SST-2 - pierwsza pełna konfiguracja XAI",
        "Wspólna próba 250 ID dla wszystkich 39 jobów. Seedy treningu 42/43/44 i metod "
        "losowych 101/102/103 są oddzielne. CI 95% są punktowe, warunkowe na "
        "checkpoint/seed; nie obejmują wariancji między treningami i nie mają korekty "
        "wielokrotnych porównań.",
        "W siatkach kolumny oznaczają seedy treningu, a wiersze seedy metod losowych. "
        "Wyniki metod deterministycznych powtarzają się w wierszach tylko dla czytelności; "
        "nie są to nowe runy. Linie łączą pięć zmierzonych k. Oś wyniku używa punktów "
        "procentowych (100 × różnica prawdopodobieństwa).",
        "Forest plots pokazują ilustracyjny, przyjęty przed rysowaniem punkt k=20%. "
        "Pozostałe k są w krzywych i statistics.json. Kontrast to metoda minus random na "
        "tych samych ID i checkpointach: korzystniej dodatnio dla comp, ujemnie dla suff. "
        "Metody losowe mają ten sam seed co random; deterministyczne używają random101.",
        "Czasy odnoszą się do ukończonych zarejestrowanych wywołań (różne n i liczby "
        "jobów), obejmują ładowanie/weryfikację/publikację. Nie są kontrolowanym "
        "benchmarkiem ani czasem rozliczonych jednostek GPU. Wykluczono pilot i "
        "wcześniejsze nieudane wywołania.",
        f"Pochodzenie: {statistics['analysis_id']}; nowa analiza {analysis_id}. "
        "Pełne dane i powiązania SHA-256 są w statistics.json oraz figure_index.json. "
        "Przedziały zakładają niezależne ID przykładów, bez bootstrapu klastrów "
        "identycznych tekstów. Wyniki nie dowodzą poprawności wyjaśnień ani przewagi EN/PL.",
        "## Figury",
        *[
            f"- [{item['name']}]({item['paths'][0]}) - [PDF]({item['paths'][1]})"
            for item in figures
        ],
    ]
    (figure_directory / "README.md").write_text("\n\n".join(captions) + "\n")
    index = {
        "analysis_id": analysis_id,
        "context": context,
        "figures": figures,
        "files": {
            p.name: fingerprint(p)
            for p in sorted(figure_directory.iterdir())
            if p.is_file() and p.name != "figure_index.json"
        },
    }
    _write_json(figure_directory / "figure_index.json", index)
    files = [figure_directory / name for name in index["files"]] + [
        figure_directory / "figure_index.json"
    ]
    archive = (
        ROOT
        / "results/large"
        / f"sst2_xai_figures_{analysis_id[-16:]}_{digest(index['files'])[:10]}.zip"
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    manifest = "sst2_figures_manifest.json"
    if not archive.exists():
        write_archive(
            figure_directory,
            archive,
            files,
            manifest,
            {"kind": "sst2_xai_figures", "analysis_id": analysis_id},
        )
    with verified_archive(archive, manifest) as (_, bundle):
        if bundle["analysis_id"] != analysis_id:
            raise ValueError("Figure archive identity mismatch")
    evidence = {
        "scope": "SST2 matched250 scientific figures, no new inference/GPU",
        "analysis_id": analysis_id,
        "statistics_path": str((data_directory / "statistics.json").relative_to(ROOT)),
        "statistics_sha256": fingerprint(data_directory / "statistics.json")["sha256"],
        "figure_directory": str(figure_directory.relative_to(ROOT)),
        "figure_index_sha256": fingerprint(figure_directory / "figure_index.json")["sha256"],
        "archive": str(archive.relative_to(ROOT)),
        "archive_fingerprint": fingerprint(archive),
        "common_n": report["common_n"],
        "unique_input_hashes": report["unique_input_hashes"],
        "jobs": len(report["jobs"]),
        "conditional_intervals": sum(len(j["statistics"]) for j in report["jobs"]),
        "paired_contrasts": len(report["comparisons"]),
        "paired_intervals": sum(len(c["results"]) for c in report["comparisons"]),
        "figures_n": len(figures),
        "versions": versions,
        "source_context": context,
        "visual_inspection": "pending",
        "limitations": [
            "conditional, pointwise CI; no seed pooling or between-model uncertainty",
            "common250 is nested in full872, not a new test sample",
            "costs describe completed publication calls, not comparable per-method benchmark",
        ],
    }
    _write_json(ROOT / "results/sst2_xai_figures_verification.json", evidence)
    print(
        json.dumps(
            {"analysis_id": analysis_id, "figures": len(figures), "archive": str(archive)},
            ensure_ascii=False,
        ),
        flush=True,
    )
    return evidence


if __name__ == "__main__":
    main()
