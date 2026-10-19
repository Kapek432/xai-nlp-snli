# Analizy danych i modeli PL

Uruchom w repozytorium `uv run python scripts/analyze_polish.py`. Wymagane są lokalne, zweryfikowane splity PolEmo/CDSC-E, checkpointy TF-IDF oraz raporty i metryki TF-IDF/BiLSTM. Skrypt nie trenuje modeli; BiLSTM jest analizowany na podstawie raportów istniejących treningów.

## Wyniki

- 29 PNG w `results/figures/`: rozkłady klas train/val/test; accuracy i macro-F1; baseline większościowy; para vs hipoteza; cechy czterech klas PolEmo; cechy pary/hipotezy CDSC-E; udział wag segmentów; historia BiLSTM; macierze pomyłek; różnice BiLSTM–TF-IDF.
- `results/polish_analysis.json`: liczebności, cechy i run ID modeli; `polish_analysis_run.json`: manifest analizy, hashe danych/modeli/raportów i wygenerowanych plików, snapshot źródeł. Pełny run pozostaje w ignorowanym `results/runs/`.
- `results/polish_analysis_verification.json`: kontrola publikacji oraz obrazów i metadanych w API.
- Przykłady prezentacyjne: `results/presentation_dataset_examples.json`, rzeczywiste ID train i hashe źródeł. W PolEmo pokazujemy oznaczone fragmenty dokumentów; etykieta dotyczy całości.

## Interpretacja i UI

Wykresy opisują aktualne treningi z seedem 42 i pełne testy jakości modeli. Nie stanowią pełnej ewaluacji XAI ani kilku seedów. Cechy LR to współczynniki modelu, a nie gotowe atrybucje wystąpień słów; udziały wag H/P nie zastępują interwencji.

Każda figura w katalogu API ma jawny język i listę datasetów. W Wynikach wybierz EN/PL i dataset. Galeria analiz jest niezależna od filtrów splitu i runu tabeli; dotyczy zapisanych przebiegów wskazanych w opisach. Porównania obejmujące oba polskie datasety mają oba identyfikatory. Backend trzeba uruchomić ponownie po zmianie katalogu konfiguracji. EN figury i wyniki nie są nadpisywane przez skrypt PL.

Galeria UI prezentuje wspólny zestaw analiz EN/PL bez krzywych kolejnych epok. Surowa historia PL i wygenerowane wykresy pozostają w artefaktach treningu i analizy.
