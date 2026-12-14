# Spotkanie 4 - materiały

- [Prezentacja PDF](spotkanie4.pdf) - 34 slajdy w motywie AGH, proporcje 16:9.
- [Źródło LaTeX Beamer](spotkanie4.tex) - edytowalna prezentacja.
- [Plan mówienia](Spotkanie4%20-%20plan%20m%C3%B3wienia.md) - objaśnienia slajdów, omówienie aplikacji i podsumowanie.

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

- Slajdy 4-6 i 9 korzystają z historycznych wyników podmiany i porównania z modelem widzącym tylko hipotezę. Slajd 7 używa kontroli długości `results/{snli,cdsc_e}_h4_length_controls.json` i powtórzenia na zaakceptowanym nowym IG `results/transformer_ig_audit_h4.json`.
- Slajd 8 korzysta z historycznego `results/nli_segment_perturbation.json`, z rankingami IG-50.
- Accuracy na slajdzie 9 pochodzi z wyników na pełnych próbach po 250 par z `web/public/xai-premise-artifacts.json`. Pokrycie top-3 dotyczy odpowiednio 227 i 244 par z porównywalnymi rankingami.
- Slajdy 10-11 korzystają z `results/transformer_ig_audit_esnli.json`: wspólna próba 197 par po akceptacji nowego IG, a nie historyczne 212. Slajd 12 pozostaje historyczną ilustracją z `web/public/xai-esnli-agreement.json`, z pominięciem dołączonych kropek.
- Slajd 14 pokazuje historyczną walidacyjną diagnostykę 50/128 kroków z `results/large/transformer_ig_ablations/`. Slajdy 13, 15-17 i 27 opisują końcowe H1 z `results/h1_convergence_summary.json` oraz `results/h1_convergence_analysis.json`: 672 warunki, 527 zaakceptowanych, kontrasty na sparowanych przecięciach.
- Slajd 18 używa `results/transformer_ig_audit_h2.json` dla zaakceptowanych nowych logitów IG; slajd 19 zachowuje historyczną diagnostykę H3 z `results/perturbation_shift.json`.
- Slajdy 20-22 korzystają z `results/large/bilstm_ab_ig_full/{snli,cdsc_e}/faithfulness.json` oraz zestawień LIME i SHAP w notatkach na spotkanie 4.
- Slajd 23 korzysta z `results/xai_cost_vs_faithfulness.csv`. Czas i wierność odnoszą się do różnych prób wskazanych na slajdzie.
- Slajd 24 przedstawia zakładki aplikacji, a slajd 25 pokazuje, jak zbadać własny tekst. Końcowe kontrole zbieżności opisano w raporcie.
- Slajd 26 otwiera część z odpowiedziami na pytania badawcze. Slajdy 27-30 podsumowują H1-H4 zgodnie z sekcją „Wnioski” raportu.

## Końcowa kontrola materiałów

Prezentacja zachowuje 34 slajdy i motyw AGH. Zaktualizowano kohorty e-SNLI, kontrasty H1, porównania H2, kontrolę długości H4 oraz ograniczenia SST-2. Historyczne figury i przykłady są jawnie oznaczone. Wszystkie końcowe liczby odnoszą się do właściwych wspólnych ID po selekcji; nie porównujemy średnich z historycznych i nowych kohort jako efektu metody. Raport jest źródłem pełnych przedziałów i wykazów wykluczeń.
