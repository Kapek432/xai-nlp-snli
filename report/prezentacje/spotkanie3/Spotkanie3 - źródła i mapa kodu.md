# Spotkanie 3 - źródła i mapa kodu

Jedyną wersją narracji jest `spotkanie3.tex` oraz odpowiadający mu plan mówienia. Poniżej znajduje się mapa źródeł do pytań podczas spotkania. Dokładne fingerprinty i identyfikatory przykładów zapisano w `generated/source_manifest.json`.

## Slajdy 1-6: cel i zakres

Poprzedni układ graficzny pochodzi z `report/prezentacje/spotkanie2/spotkanie2.tex`; motyw znajduje się w `report/Beamer_theme_AGH__3_/`. Pytania badawcze: `report/sections/cel_zakres.tex`. Zbiory i etykiety: `common/tasks.py`, konfiguracje w `configs/`, manifesty danych w historiach eksperymentów. Rozmiary testów na slajdzie 5 są zgodne z zapisanymi metrykami treningów końcowych.

Slajd 6 rozróżnia 250 wspólnych tekstów testowych XAI SST-2 od 12 różnych par walidacyjnych diagnostyki B (6 SNLI + 6 CDSC-E). Liczbę 12 sprawdzono po unikalnym `input_digest` wszystkich 90 importów IG w rekordach kampanii `results/bilstm_method_comparison_plan.json`. Sumę 81 zaakceptowanych par model-wejście i zakres 3-6 na model sprawdzono w grupach zweryfikowanego `plot_data.json`. To inne jednostki niż liczebność testu modelu.

## Slajdy 7-13: modele, liczba treningów i wyniki BiLSTM

Architektura A/B: `neural/bilstm.py`, szczególnie konstrukcja głowicy `nn.Linear` i cech `[u; v; abs(u-v); u*v]`. Slajd 7 i notatki objaśniają role czterech bloków: osobne treści zdań, wielkości różnic oraz iloczyny cech jako jawne interakcje dla liniowego klasyfikatora. Nie interpretujemy wymiarów jako nazwanych pojęć ani tych operacji jako gotowego testu wynikania. Odbiór treningów: `results/bilstm_training_import_verification.json`. Wyniki: `results/bilstm_training_comparison.json`; generator ponownie oblicza średnie i próbne SD z 45 surowych wyników końcowych oraz wymaga ich równości z podsumowaniem. Różnice B minus A są sparowane po tych samych seedach. Tabele: `generated/bilstm_en.tex`, `bilstm_pl.tex`, `paired.tex`. Liczba parametrów pochodzi z surowych wyników, a nie oszacowania ze schematu modelu.

Na slajdzie 8 liczby wariantów po zbiorach wynikają bezpośrednio z macierzy w raporcie importu BiLSTM: 3/6/2/4. Siatka strojenia w `configs/bilstm_variants.yaml` ma cztery osie po dwie wartości: hidden size, learning rate, dropout, batch size. Daje to 16 prób na wariant. Slajd 10 oddziela 240 prób strojenia od 45 końcowych powtórzeń.

## Slajdy 14-15: Transformery

Źródła: `results/transformer_training_archives_verification.json`, `results/transformer_training_local_import.json` oraz oryginalne `result.json` w zaimportowanych historiach. Generator sprawdza fingerprint raportu odbioru i zgodność zapisanych metryk wszystkich 12 modeli; nie powtarza pełnej inferencji testowej. Podsumowanie jest średnią i SD z seedów 42, 43, 44. Źródła architektur i pretrainingu są w bibliografii raportu: Sanh i in. (2019), Mroczkowski i in. (2021).

Na slajdzie 9 liczba czterech konfiguracji wynika z osobnego dostrajania dla czterech zbiorów, a liczba trzech powtórzeń z seedów 42/43/44. Siatka w `configs/config.yaml` obejmuje dwa learning rate, dwa weight decay i dwa limity długości wejścia na zbiór: 8 prób na zbiór. Zgodność liczby ośmiu prób i trzech końcowych seedów potwierdza raport odbioru archiwów. Slajd 10 pokazuje 32 próby strojenia i 12 treningów końcowych.

Slajd 15: `scripts/prepare_transformer_comparison_slide.py` odczytuje podsumowanie 15 wariantów BiLSTM, oryginalne metryki 12 Transformerów i siedem CSV wcześniejszych modeli. Weryfikuje pełne testy o tych samych liczebnościach, trzy końcowe seedy oraz fakt, że wskazane warianty BiLSTM mają wyższe raportowane macro-F1 od pozostałych zapisanych baseline’ów. Porównanie najwyższych średnich jest opisowe i post hoc; nie zmienia selekcji eksperymentalnych. Źródła i runy: `generated/transformer_vs_best_nontransformer.json`. Średnie i SD obliczono z zapisanych wyników; nie wykonano treningów ani inferencji.

## Slajdy 16-22: metody, IG i metryki

Implementacje: `explain/ig.py`, `grad_x_input.py`, `occlusion.py`, `lime_expl.py`, `shap_expl.py`, `attention.py`, `random_baseline.py`. Uzgodnienie słów i perturbacji: `explain/perturbation_context.py`, `eval/`. Definicja IG: Sundararajan i in. (2017), cytowanie `sundararajan2017`; metryki comp./suff.: DeYoung i in. (2020), `deyoung2020`. Pełna bibliografia jest w `report/literatura.bib`, lokalna dokumentacja dowodów literaturowych w `report/citation_evidence_audit.md`.

Kontrola Captum przy 256 punktach: `results/bilstm_ig_gauss_B_validation_analysis.json`; maksymalna różnica surowych atrybucji wynosi dokładnie `3.984412855206898e-09`, na slajdzie zaokrąglona do `3.98e-09`. Adaptacyjna diagnostyka: `results/bilstm_ig_diagnostics_completion.json`. To odrębne kontrole; nie twierdzimy, że Captum sprawdzono na wszystkich rozdzielczościach adaptacyjnych. Tabela dostępności pochodzi z grup w zweryfikowanych danych wykresów BiLSTM B.

Slajdy 17-20 rozdzielają intuicję IG, zupełność, porównanie implementacji i kontrolę zbieżności. Protokół i progi: `results/bilstm_ig_diagnostics_plan.json`; warunki ostatniej pary rozdzielczości: `explain/gauss_refinement_diagnostic.py`. Kryteria dotyczą ostatnich dwóch kolejnych poziomów, a dokładniejszy musi mieć co najmniej 1024 punkty. Przykład sumy wkładów 2,98 przy zmianie logitu 3 nie pochodzi z pomiarów. Slajd 21 pokazuje dostępność zaakceptowanych ocen model-wejście, a 22 metryki wierności.

## Slajdy 23-24: SST-2 XAI

Dowody odbioru i statystyk: `results/sst2_xai_import_verification.json`, `results/sst2_xai_statistics_verification.json`, `results/sst2_xai_figures_verification.json`. Właściwe dane: wskazany w ostatnim pliku `statistics_path` z analizą `sst2-common250`. Generator kontroluje SHA-256 źródła. Na slajdach pokazano siedem metod dla treningu 42 i seeda metod losowych 101. Każda krzywa korzysta z tych samych 250 wejść, nie z mieszanki prób 872/250. Przedziały: percentylowy bootstrap 1000 losowań, 95%, punktowo i warunkowo względem checkpointu oraz seeda metody. Krzywe nie agregują zmienności treningów.

## Slajdy 25-32: PolEmo2, SNLI i pozostałe porównania Transformerów

Slajdy 25-30 pokazują PolEmo2, SNLI i CDSC-E. Źródła CDSC-E to `results/cdsc_e_xai_analysis.json` i `results/cdsc_e_xai_import_verification.json`. Slajdy 31-32 zestawiają wartości z analiz wspólnych 250 wejść każdego zbioru przy progu 20%, treningu 42 i seedzie metod losowych 101.

## Slajdy 33-35: BiLSTM B

Źródła: `results/bilstm_method_comparison_completion.json`, `results/bilstm_method_comparison_analysis.json`, `results/bilstm_method_figures_verification.json`. Dane krzywych: `results/figures/bilstm-methods-9554969945a38ad4/plot_data.json`, sprawdzane po SHA-256. Slajdy wykorzystują B/fastText, seed treningu 42, sześć wspólnych zaakceptowanych wejść każdego zbioru. Metody losowe: seed 101. Tabela wrażliwości pokazuje różnicę IG minus occlusion/delete dla k=20% w p.p. prawdopodobieństwa. Nazwa metody occlusion/delete i perturbacja użyta do jej oceny są oddzielnymi ustawieniami. Brak populacyjnych CI i testów istotności dla celowo dobranej próby B.

## Slajdy 39-40: rzeczywiste mapy atrybucji

SNLI: pozycja źródłowa 7281 w `val` z `results/bilstm_ig_validation_plan.json`. Wybrano ją jako ilustrację różnic między metodami. Ponowne obliczenie na zapisanym BiLSTM B/fastText z seedem 42 korzysta z jednej klasy docelowej (wynikanie). IG: logit, PAD, Gauss w float64, suma wkładów po wymiarach embeddingu. Dla 512 i 1024 punktów błąd zupełności wynosi najwyżej 0,01 logitu, a największa zmiana atrybucji słowa najwyżej 0,001. Okluzja usuwa pojedyncze słowa. LIME używa 500 perturbacji, a SHAP budżetu 2049 ocen (oba seed 101, usuwanie). Surowe atrybucje i parametry sprawdzenia są w `generated/snli_disagreement_example.json`.

CDSC-E: najkrótsze wejście rangi 0, pozycja 78 w `val`, B/fastText, seed treningu 42. Zapisane IG, occlusion/delete, LIME 101 i SHAP 101 wyjaśniają przewidywaną klasę neutral. Kontekst podaje manifest źródeł, a surowe rekordy weryfikuje `eval/bilstm_figure_data.py:verified_comparison`. Na obu slajdach natężenie kolorów jest skalowane osobno dla każdej metody.

## Odczyt wykresów i wnioski na slajdach 23-24 oraz 33-34

Kotwice liczbowe z k=20% zapisano w `generated/plot_commentary.json`, wraz z SHA-256 źródeł. SST-2 korzysta ze zweryfikowanego `statistics_path` analizy wspólnych 250 tekstów; BiLSTM B ze zweryfikowanego `plot_data.json`, grup B/fastText i seeda 42. Wykresy i wartości nie zostały przeliczone nowym modelem. Wnioski są opisowe, warunkowe względem checkpointu, seeda metody i próby. Nie wnioskujemy o istotności całych krzywych z nakładania pasm, nie przenosimy wniosków między datasetami i nie wyznaczamy populacyjnych CI z sześciu celowo dobranych par B. Przykładowy próg 20% nie jest optimum wybranym na teście.

## Slajdy 38-39: podsumowanie metod XAI

Slajd 38 zlicza korzystniejsze średnie od rankingu losowego i najlepsze średnie osobno dla comp. i suff. w ośmiu ustawieniach (cztery zbiory, dwa sposoby oceny). SST-2 korzysta z analizy wspólnych 250 wejść wskazanej w `results/sst2_xai_figures_verification.json`. Pozostałe trzy zbiory korzystają z `results/polemo2_xai_analysis.json`, `results/snli_xai_analysis.json` i `results/cdsc_e_xai_analysis.json`. Slajd 39 bierze najlepsze średnie ze wspólnych prób B/fastText w `results/figures/bilstm-methods-9554969945a38ad4/plot_data.json`. Wybór według niezaokrąglonych średnich przy progu 20%, treningu 42 i seedzie metod losowych 101.

## Slajd 40: aktualizacja aplikacji

Zakres odniesienia to slajdy aplikacji z `spotkanie2.tex`. API: `api/main.py`, `api/registry.py`, `api/explainers.py`, `api/comparison.py`. Interfejs: `web/src/pages/ExplorerPage.tsx`, `MethodComparisonPage.tsx`, `FaithfulnessPage.tsx` i `ResultsPage.tsx`. Rejestr modeli i status funkcji sprawdzono przez HTTP TestClient. Stan i hashe źródeł zapisano w `generated/application_status.json`. Dane „Wierności” pochodzą z zapisanej ewaluacji Transformerów, a metryki modeli z eksportu `scripts/export_web_model_metrics.py`.

## Slajdy 39-40: ograniczenia i dalsze prace

Dalsze analizy dotyczą użycia przesłanki, zgodności z e-SNLI i pełnej macierzy ablacji.

## Zakres doprecyzowań metodologicznych

Kontrole numeryczne na slajdach 19-21 pozostają kontrolami BiLSTM B. Zapisane krzywe Transformerów korzystają z IG-50; `explain/ig.py` ustawia w Captum `riemann_middle`, a konfiguracja ewaluacji używa 50 kroków. Nie wykonano tu adaptacyjnej kontroli tych krzywych. Zastrzeżenie nie zmienia oryginalnych wartości ani fingerprintów wyników.

Opis LIME odpowiada `explain/lime_expl.py`: `feature_selection="none"` i ważona regresja Ridge. Ograniczenie SST-2 wynika z grupowania identycznych tekstów zamiast źródłowych zdań. Doprecyzowanie A/B odpowiada opisowi osobnego strojenia i różnych głowic w metodologii raportu.
