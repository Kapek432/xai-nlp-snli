# Spotkanie 4 - materiały

- [Prezentacja PDF](spotkanie4.pdf) - 31 slajdów w motywie AGH, proporcje 16:9.
- [Źródło LaTeX Beamer](spotkanie4.tex) - edytowalna prezentacja.
- [Plan mówienia](Spotkanie4%20-%20plan%20m%C3%B3wienia.md) - objaśnienia slajdów i scenariusz demonstracji.

## Odtworzenie

Prezentacja kompiluje się z zapisanych figur. W katalogu tych materiałów uruchom:

```bash
tectonic spotkanie4.tex
```

Dwie nowe figury odtwarza polecenie z głównego katalogu repozytorium:

```bash
uv run --no-sync python -m scripts.prepare_meeting4_figures
```

Wykres podmiany wymaga lokalnych podsumowań w `results/large/premise_attribution_groups/{snli,cdsc_e}/by_label.json`. Wykres błędu zupełności korzysta z eksportu `web/public/xai-ig-ablations.json`. Kompilacja prezentacji nie wymaga checkpointów ani ponownego liczenia wyników.

## Źródła liczb

- Slajdy 4-7 i 9 korzystają z zapisanych wyników podmiany przesłanki i porównania z modelem widzącym tylko hipotezę. Opis i komendy są w notatkach na spotkanie 4.
- Slajd 8 korzysta z `results/nli_segment_perturbation.json`.
- Slajdy 10-12 korzystają z `web/public/xai-esnli-agreement.json`. Wartości uwzględniają wykluczenie kropek dołączonych do końca słowa.
- Slajdy 13-16 zestawiają pilotaż oraz rozszerzoną walidację z `results/large/transformer_ig_ablations/`. Większa próba zawiera wejścia z pilotażu.
- Slajdy 17-19 korzystają kolejno z `results/transformer_ig_test_ablations.json`, `results/attention_agreement.json` i `results/perturbation_shift.json`.
- Slajdy 20-22 korzystają z `results/large/bilstm_ab_ig_full/{snli,cdsc_e}/faithfulness.json` oraz zestawień LIME i SHAP w notatkach na spotkanie 4.
- Slajd 23 korzysta z `results/xai_cost_vs_faithfulness.csv`. Czas i wierność odnoszą się do różnych prób wskazanych na slajdzie.
- Slajdy 24-25 opisują funkcje aplikacji i przebieg demonstracji. Plan mówienia wskazuje slajdy zastępcze na wypadek problemu z demonstracją.
- Slajdy 26-27 podsumowują H1-H4 zgodnie z sekcją „Wnioski” raportu.
