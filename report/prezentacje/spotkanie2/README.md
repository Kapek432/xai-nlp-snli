# Prezentacja — Spotkanie 2 (Beamer AGH)

Szkielet slajdów Etapu 2 na motywie AGH.

## Ważne

- **Nie używamy** grafik z `report/Beamer_theme_AGH__3_/img/` (logo innego wydziału).
- Motyw AGH i tak rysuje znak AGH TikZ-em; `\logo{}` i `\titlegraphic{}` są puste.
- Figury biorą się z `results/figures/` (ścieżka względna z tego katalogu).
- Zrzuty aplikacji (`app_*.png`) są w `figures/` w tym katalogu.

## Przed kompilacją

Upewnij się, że masz PNG w `results/figures/` (notebook + `analyze_baseline_features.py`).

## Kompilacja

```bash
cd report/prezentacje/spotkanie2
tectonic spotkanie2.tex
```

PDF: `spotkanie2.pdf` w tym katalogu.

## Edycja treści

Zarys merytoryczny: `docs/Spotkanie2 - prezentacja zarys.md`.  
Motyw sty: `report/Beamer_theme_AGH__3_/`.

## Aktualny zestaw wyników (2026-10-17)

- Baseline: `20261017T175206866494Z-baseline_train-ab9222db`.
- BiLSTM: `20261017T183108918622Z-bilstm_train-e87bd014`.
- Seed: 42; nowy grupowy podział SST-2 (60 610 / 6739 / 872).
- Metryki, modele, notebook, figury, źródło i PDF mają zapis hashy w
  `results/presentation_snapshot.json`. Zapis opisuje stan w chwili weryfikacji;
  po ponownym treningu lub edycji trzeba go odświeżyć.
- Zrzuty `figures/app_*.png` pochodzą z aktualnego UI. TeX pokazuje czytelne
  fragmenty pełnych zrzutów przez `trim`/`clip`; przy zrzucie w innym rozmiarze
  należy ponownie dobrać granice kadrowania.
- Podczas weryfikacji frontend działał na `http://127.0.0.1:5180/`, ponieważ
  port 5173 był zajęty przez inną aplikację. API: `http://127.0.0.1:8000/`.
