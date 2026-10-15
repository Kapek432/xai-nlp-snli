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
