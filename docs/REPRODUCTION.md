# Odtwarzanie eksperymentów

Krótki indeks. Szczegóły H1–H4 i kontroli metodologicznych są w plikach poniżej; pełne historie treningów i XAI leżą lokalnie w `data/processed/`, `models/`, `results/large/` (poza gitem).

## Dane i modele

- [Sprint 1 — EN](Sprint1%20-%20uruchomienie.md): SST-2, SNLI, baseline’y, BiLSTM
- [Przygotowanie PL](PL%20-%20przygotowanie%20danych.md): PolEmo2.0-IN, CDSC-E
- [Audyt kierunku CDSC-E](CDSC-E%20-%20audyt%20kierunku.md)
- Checkpointy: ścieżki w `configs/config.yaml` (`app.models`); transfer przez `scripts/export_ui_assets.py` / `import_ui_assets.py` (README)

## Analizy raportu (lokalnie, CPU)

Komendy H1–H4: [README](../README.md#odtworzenie-analiz-ze-spotkania-4) oraz [Spotkanie 4](Spotkanie4%20-%20start%20ewaluacji.md).

Podsumowania w gicie: `results/transformer_ig_test_ablations.json`, `attention_agreement.json`, `perturbation_shift.json`, `nli_segment_perturbation.json`, metryki CSV, figury `results/figures/stage3_*`.

Publikacje XAI wskazują rejestry `results/{dataset}_xai_import_verification.json` (ścieżki do lokalnych archiwów).

## Colab (GPU)

| Notebook | Rola |
| --- | --- |
| [XAI Drive](../notebooks/colab_xai_drive_resume.ipynb) | ewaluacja XAI z wznowieniem na Drive |
| [audyt IG](../notebooks/colab_transformer_ig_audit.ipynb) | audyt zbieżności IG |
| [H1](../notebooks/colab_h1_convergence.ipynb) | powtórzenie H1 z kontrolą zbieżności |

Paczki: `scripts.package_colab_xai`, `package_transformer_ig_audit`, `package_h1_convergence`.

## Metodologia i decyzje

- [Korekty IG i kontrole](Korekty%20metodologiczne%20-%20IG%20i%20kontrole.md)
- [H1 / H2 / e-SNLI](H1%20-%20kontrola%20zbieznosci%20i%20domkniecie%20H2%20eSNLI.md)
- [Dziennik decyzji](decisions.md)
- [Przegląd końcowy](Przeglad%20koncowy%20-%202026-11-18.md)
- [Plan realizacji](Plan%20realizacji.md) (historia sprintów)
