# Prezentacja — Spotkanie 2

Prezentacja EN/PL ma 52 slajdy. Dane i wyniki obu języków są zestawione w tych samych sekcjach: dane/przykłady/rozkłady klas, TF-IDF, BiLSTM, porównanie, aplikacja i kolejne etapy. Nie wyświetla dat organizacyjnych ani narracji o dodawaniu polskiego do wcześniejszej wersji.

## Źródła i odtworzenie

- Kolejność: `docs/Spotkanie2 - outline.md`; notatki: `docs/Spotkanie2 - plan mówienia.md`.
- EN: `notebooks/01_sprint1_presentation.ipynb` i `scripts/analyze_baseline_features.py`.
- PL: `uv run python scripts/analyze_polish.py` generuje 29 wykresów z istniejących modeli, raportów i zweryfikowanych danych. Nie trenuje modeli i nie nadpisuje figur EN.
- Wymagane lokalne checkpointy i dane są poza Git; najpierw odtwórz/skopiuj je zgodnie z głównym README.
- `results/polish_analysis.json` zawiera liczebności klas, cechy i identyfikatory treningów. `results/polish_analysis_run.json` oraz pełny katalog runu dokumentują hashe wejść, wyjść i źródeł.
- Przykłady PL: `results/presentation_dataset_examples.json`; rzeczywiste ID train, fragmenty oraz sumy źródeł. W PolEmo etykieta dotyczy dokumentu.
- Obecne wyniki EN/PL pochodzą z seedu 42. Pełne powtórzenia, XAI i ablacje pozostają planem.
- Zrzuty aplikacji `figures/app_progress_models.png` i `app_progress_plan.png` przedstawiają aktualny postęp EN/PL.

## Kompilacja

```bash
cd report/prezentacje/spotkanie2
tectonic spotkanie2.tex
```

Motyw AGH pochodzi z `report/Beamer_theme_AGH__3_/`; nie używamy grafik z jego katalogu `img/` (inny wydział). Figury analizy są czytane z `results/figures/`, zrzuty aplikacji z lokalnego `figures/`. Motyw emituje ostrzeżenia nullfont/ICC; sprawdzamy render PDF. Hashy aktualnych materiałów szukaj w `results/presentation_snapshot.json`; poprzednie snapshoty pozostają historyczne.
