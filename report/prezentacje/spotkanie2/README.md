# Prezentacja — Spotkanie 2

Prezentacja EN/PL ma 54 slajdy. Dane i wyniki obu języków są zestawione w tych samych sekcjach: dane/przykłady/rozkłady klas, TF-IDF, BiLSTM, porównanie, aplikacja i kolejne etapy. Nie wyświetla dat organizacyjnych ani narracji o dodawaniu polskiego do wcześniejszej wersji.

## Źródła i odtworzenie

- Kolejność: `docs/Spotkanie2 - outline.md`; notatki: `docs/Spotkanie2 - plan mówienia.md`.
- EN: `uv run python scripts/analyze_english.py` odtwarza predykcje istniejących checkpointów i sprawdza accuracy oraz macro-F1 względem zapisanych wyników. Tworzy macierze pomyłek, metryki większościowe wyznaczone na train oraz 13 wykresów. Starszy wykres udziału wag pochodzą z notebooka i `scripts/analyze_baseline_features.py`.
- EN: `results/english_analysis.json` zapisuje weryfikację metryk, macierze i dostępność historii; `results/english_analysis_run.json` dokumentuje wejścia, wyjścia i źródła. Historii kolejnych epok EN nie zapisano, więc nie odtwarzamy jej z końcowych checkpointów.
- PL: `uv run python scripts/analyze_polish.py` generuje 29 wykresów z istniejących modeli, raportów i zweryfikowanych danych. Nie trenuje modeli i nie nadpisuje figur EN.
- Wymagane lokalne checkpointy i dane są poza Git; najpierw odtwórz/skopiuj je zgodnie z głównym README.
- `results/polish_analysis.json` zawiera liczebności klas, cechy i identyfikatory treningów. `results/polish_analysis_run.json` oraz pełny katalog runu dokumentują hashe wejść, wyjść i źródeł.
- Przykłady PL: `results/presentation_dataset_examples.json`; rzeczywiste ID train, fragmenty oraz sumy źródeł. W PolEmo etykieta dotyczy dokumentu.
- Tabele EN/PL mają jednakowe kolumny; metryki i wykresy porównań używają procentów, wspólnych kolorów i skal. Metadane treningów pozostają w manifestach, poza treścią slajdów.
- Model większościowy zawsze przewiduje najczęstszą klasę z train. Obcięcie oznacza pominięcie nadmiarowych tokenów na wejściu, bez usuwania przykładu z testu.
- Zrzuty aplikacji `figures/app_progress_models.png` i `app_progress_plan.png` przedstawiają aktualny postęp EN/PL.

## Kompilacja

```bash
cd report/prezentacje/spotkanie2
tectonic spotkanie2.tex
```

Motyw AGH pochodzi z `report/Beamer_theme_AGH__3_/`; nie używamy grafik z jego katalogu `img/` (inny wydział). Figury analizy są czytane z `results/figures/`, zrzuty aplikacji z lokalnego `figures/`. Motyw emituje ostrzeżenia nullfont/ICC; sprawdzamy render PDF. Hashy aktualnych materiałów szukaj w `results/presentation_snapshot.json`; poprzednie snapshoty pozostają historyczne.
