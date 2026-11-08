"""Export matched-cohort scientific figures and a meeting packet, without model calls."""

from __future__ import annotations

import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.archives import verified_archive, write_archive
from common.runs import _write_json
from eval.bilstm_figure_data import build_plot_data, verified_comparison
from eval.bilstm_figure_plotting import render_figures
from neural.bilstm_ig_validation import digest, fingerprint


def main():
    """Freeze plotting inputs and all cohort choices, then export checksummed PNG/PDF files."""
    plan, records, report, sources = verified_comparison()
    data = build_plot_data(plan, records, report)
    if data["curve_cells"] != 1950 or data["illustrative_contrasts"] != 360:
        raise ValueError("Incomplete figure condition matrix")
    context = {
        "sources": sources,
        "source_plan_id": plan["plan_id"],
        "implementation": {
            name: fingerprint(ROOT / name)
            for name in (
                "eval/bilstm_figure_data.py",
                "eval/bilstm_figure_plotting.py",
                "scripts/plot_bilstm_method_comparison.py",
            )
        },
        "settings": {
            "cohort": "IG accepted, same IDs for all 13 curves within each model",
            "illustrative_k": 20,
            "overview_training_seed": 42,
            "overview_method_seed": 101,
            "units": "percentage points = 100 * probability difference",
            "intervals": "none; empirical paired input differences shown",
            "planned_figures": 23,
        },
        "versions": {name: importlib.metadata.version(name) for name in ("matplotlib", "numpy")},
    }
    analysis_id = "bilstm-methods-" + digest(context)[:16]
    directory = ROOT / "results/figures" / analysis_id
    directory.mkdir(parents=True, exist_ok=True)
    index_path = directory / "figure_index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if index["context"] != context or index["plot_data_digest"] != digest(data):
            raise ValueError("Existing figure context differs")
        for name, info in index["files"].items():
            if fingerprint(directory / name) != info:
                raise ValueError("Existing figure artifact changed; preserve before rebuilding")
        figures = index["figures"]
        bundle = directory / "bilstm_b_meeting_figures.pdf"
    else:
        _write_json(
            directory / "plot_data.json",
            {"analysis_id": analysis_id, "context": context, "data": data},
        )
        figures, bundle = render_figures(data, directory)
        paragraphs = [
            "# BiLSTM B - figury diagnostyczne na wspólnych wejściach",
            "Celowa próba val SNLI/CDSC-E. Wszystkie krzywe w obrębie modelu używają tych samych "
            "ID zaliczonych przez IG: łącznie 81/90, z n=3-6/6 w poszczególnych modelach. "
            "Pozostałe dziewięć IG pozostaje niedostępnych; referencje mają pełne 90/90 poza "
            "filtrem wykresu.",
            "Jednostki: punkty procentowe, czyli 100 razy różnica prawdopodobieństwa. "
            "Comp: większe korzystniejsze; suff: mniejsze korzystniejsze. Ujemne wartości "
            "zachowano. Linie łączą pięć zmierzonych k; krótkie wejścia dają dyskretne liczby "
            "wybranych słów.",
            "Figury główne pokazują fastText, seed treningu 42 i seed 101 metod losowych, "
            "oba języki oraz osobne delete/mask. Aneks zachowuje wszystkie warianty i seedy. "
            "Nie uśredniano seedów ani nie dodano CI populacyjnych.",
            "Punkty w figurach paired przedstawiają pojedyncze sparowane różnice IG minus "
            "referencja przy ilustracyjnym k=20%; romb to ich średnia. Przesunięcie pionowe "
            "rozsuwa punkty i nie zmienia wyniku. Rozrzut empiryczny nie jest przedziałem "
            "ufności. Dodatnia różnica comp i ujemna suff sprzyja IG.",
            "To wyniki warunkowe na zgodnych checkpointach, targetach i dostępności IG; "
            "nie stanowią rankingu populacyjnego metod ani dowodu przewagi jednego języka. "
            "Nie wykonywano modeli ani nowych eksperymentów podczas rysowania.",
            "[Pakiet trzech głównych figur PDF](bilstm_b_meeting_figures.pdf). "
            "Dane każdej krzywej i każdego punktu są w plot_data.json; "
            "hashe źródeł i eksportów w figure_index.json.",
            "## Figury",
            *[f"- {f['name']}: [PNG]({f['paths'][0]}) | [PDF]({f['paths'][1]})" for f in figures],
        ]
        (directory / "README.md").write_text("\n\n".join(paragraphs) + "\n")
        exports = [directory / name for f in figures for name in f["paths"]]
        exports += [bundle, directory / "plot_data.json", directory / "README.md"]
        index = {
            "analysis_id": analysis_id,
            "context": context,
            "plot_data_digest": digest(data),
            "figures": figures,
            "files": {p.name: fingerprint(p) for p in exports},
        }
        _write_json(index_path, index)
    if len(figures) != 23:
        raise ValueError("Expected 23 paired raster/vector figures")
    presentation = ROOT / "report/prezentacje/spotkanie3/figures" / analysis_id
    presentation.mkdir(parents=True, exist_ok=True)
    primary = [
        directory / name for f in figures if f["kind"] == "meeting" for name in f["paths"]
    ] + [bundle]
    for source in primary:
        destination = presentation / source.name
        if destination.exists() and fingerprint(destination) != fingerprint(source):
            raise ValueError("Presentation export conflicts with existing content")
        if not destination.exists():
            shutil.copyfile(source, destination)
    presentation_manifest = {
        "analysis_id": analysis_id,
        "source_figure_index": fingerprint(index_path),
        "files": {p.name: fingerprint(presentation / p.name) for p in primary},
        "scope": data["scope"],
        "common_inputs": 81,
        "planned_inputs": 90,
    }
    _write_json(presentation / "manifest.json", presentation_manifest)
    archive = ROOT / "results/large" / f"{analysis_id}_figures.zip"
    files = [directory / name for name in index["files"]] + [index_path]
    if not archive.exists():
        write_archive(
            directory, archive, files, "bilstm_figures_manifest.json", {"analysis_id": analysis_id}
        )
    with verified_archive(archive, "bilstm_figures_manifest.json") as (_, manifest):
        if manifest["analysis_id"] != analysis_id or len(manifest["files"]) != len(files):
            raise ValueError("Figure archive identity or inventory differs")
        for path in files:
            if manifest["files"][path.name] != fingerprint(path):
                raise ValueError("Figure archive bytes differ from current exports")
    proof = {
        "analysis_id": analysis_id,
        "complete": True,
        "source_plan_id": plan["plan_id"],
        "figure_directory": str(directory.relative_to(ROOT)),
        "figure_pairs": len(figures),
        "main_figures": 3,
        "appendix_figures": 20,
        "curve_cells": 1950,
        "illustrative_contrasts": 360,
        "common_inputs": 81,
        "planned_inputs": 90,
        "unavailable_IG": 9,
        "figure_index_fingerprint": fingerprint(index_path),
        "plot_data_fingerprint": fingerprint(directory / "plot_data.json"),
        "presentation_directory": str(presentation.relative_to(ROOT)),
        "presentation_manifest_fingerprint": fingerprint(presentation / "manifest.json"),
        "archive": str(archive.relative_to(ROOT)),
        "archive_fingerprint": fingerprint(archive),
        "visual_inspection": "pending",
        "new_model_calls": False,
        "population_CIs": False,
    }
    _write_json(ROOT / "results/bilstm_method_figures_verification.json", proof)
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
