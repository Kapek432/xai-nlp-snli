# Odtwarzanie eksperymentów

Pełne historie treningów i XAI są lokalne (`data/processed/`, `models/`, `results/large/`). W gicie: kod, config, podsumowania i eksporty UI.

## Dane i modele

- [Dane i trening od zera](DATA.md) — SST-2 / SNLI / PolEmo / CDSC-E, baseline’y, BiLSTM
- Checkpointy demonstracyjne: `configs/config.yaml` → `app.models`; transfer: `scripts/export_ui_assets.py` / `import_ui_assets.py` ([README](../README.md#przeniesienie-kompletu-zasobów-aplikacji))

## Analizy raportu (CPU)

Komendy H1–H4: [README](../README.md#odtworzenie-analiz-h1h4).

Podsumowania w gicie: `results/transformer_ig_test_ablations.json`, `attention_agreement.json`, `perturbation_shift.json`, `nli_segment_perturbation.json`, metryki CSV, `results/figures/stage3_*`.

Publikacje XAI: ścieżki w `results/{dataset}_xai_import_verification.json`.

## Colab (GPU)

| Notebook | Rola |
| --- | --- |
| [colab_xai_drive_resume](../notebooks/colab_xai_drive_resume.ipynb) | ewaluacja XAI z wznowieniem na Drive |
| [colab_transformer_ig_audit](../notebooks/colab_transformer_ig_audit.ipynb) | audyt zbieżności IG |
| [colab_h1_convergence](../notebooks/colab_h1_convergence.ipynb) | powtórzenie H1 |

Paczki: `scripts.package_colab_xai`, `package_transformer_ig_audit`, `package_h1_convergence`.

## Raport i prezentacje

```bash
(cd report && tectonic main.tex)
(cd report/prezentacje && tectonic spotkanie4.tex)
```

Tabele końcowego e-SNLI i czasów na SNLI oraz wykres perturbacji segmentów i krzywe wierności można odtworzyć z zapisanych podsumowań przez `uv run python -m report.analysis.final_report_artifacts` z katalogu głównego projektu.

Harmonogram projektu: `report/Harmonogram.tex`.
