# Spotkanie 3 - źródła i mapa kodu

Jedyną wersją narracji jest `spotkanie3.tex` oraz odpowiadający mu plan mówienia. Poniżej znajduje się mapa źródeł do pytań podczas spotkania. Dokładne fingerprinty i identyfikatory przykładów zapisano w `generated/source_manifest.json`.

## Slajdy 1-5: cel i zakres

Poprzedni układ graficzny pochodzi z `report/prezentacje/spotkanie2/spotkanie2.tex`; motyw znajduje się w `report/Beamer_theme_AGH__3_/`. Pytania badawcze: `report/sections/cel_zakres.tex`. Zbiory i etykiety: `common/tasks.py`, konfiguracje w `configs/`, manifesty danych w historiach eksperymentów. Rozmiary testów na slajdzie 5 są zgodne z zapisanymi metrykami treningów końcowych.

## Slajdy 6-12: modele, liczba treningów i wyniki BiLSTM

Architektura A/B: `neural/bilstm.py`, szczególnie konstrukcja głowicy `nn.Linear` i cech `[u; v; abs(u-v); u*v]`. Slajd 6 i notatki objaśniają role czterech bloków: osobne treści zdań, wielkości różnic oraz iloczyny cech jako jawne interakcje dla liniowego klasyfikatora. Nie interpretujemy wymiarów jako nazwanych pojęć ani tych operacji jako gotowego testu wynikania. Odbiór treningów: `results/bilstm_training_import_verification.json`. Wyniki: `results/bilstm_training_comparison.json`; generator ponownie oblicza średnie i próbne SD z 45 surowych wyników końcowych oraz wymaga ich równości z podsumowaniem. Różnice B minus A są sparowane po tych samych seedach. Tabele: `generated/bilstm_en.tex`, `bilstm_pl.tex`, `paired.tex`. Liczba parametrów pochodzi z surowych wyników, a nie oszacowania ze schematu modelu.

Na slajdzie 7 liczby wariantów po zbiorach wynikają bezpośrednio z macierzy w raporcie importu BiLSTM: 3/6/2/4. Siatka strojenia w `configs/bilstm_variants.yaml` ma cztery osie po dwie wartości: hidden size, learning rate, dropout, batch size. Daje to 16 prób na wariant. Slajd 9 oddziela 240 prób strojenia od 45 końcowych powtórzeń.

## Slajd 13: Transformery

Źródła: `results/transformer_training_archives_verification.json`, `results/transformer_training_local_import.json` oraz oryginalne `result.json` w zaimportowanych historiach. Generator sprawdza fingerprint raportu odbioru i zgodność zapisanych metryk wszystkich 12 modeli; nie powtarza pełnej inferencji testowej. Podsumowanie jest średnią i SD z seedów 42, 43, 44. Źródła architektur i pretrainingu są w bibliografii raportu: Sanh i in. (2019), Mroczkowski i in. (2021).

Na slajdzie 8 liczba czterech konfiguracji wynika z osobnego dostrajania dla czterech zbiorów, a liczba trzech powtórzeń z seedów 42/43/44. Siatka w `configs/config.yaml` obejmuje dwa learning rate, dwa weight decay i dwa limity długości wejścia na zbiór: 8 prób na zbiór. Zgodność liczby ośmiu prób i trzech końcowych seedów potwierdza raport odbioru archiwów. Slajd 9 pokazuje 32 próby strojenia i 12 treningów końcowych.

## Slajdy 14-17: metody, IG i metryki

Implementacje: `explain/ig.py`, `grad_x_input.py`, `occlusion.py`, `lime_expl.py`, `shap_expl.py`, `attention.py`, `random_baseline.py`. Uzgodnienie słów i perturbacji: `explain/perturbation_context.py`, `eval/`. Definicja IG: Sundararajan i in. (2017), cytowanie `sundararajan2017`; metryki comp./suff.: DeYoung i in. (2020), `deyoung2020`. Pełna bibliografia jest w `report/literatura.bib`, lokalna dokumentacja dowodów literaturowych w `report/citation_evidence_audit.md`.

Kontrola Captum przy 256 punktach: `results/bilstm_ig_gauss_B_validation_analysis.json`; maksymalna różnica surowych atrybucji wynosi dokładnie `3.984412855206898e-09`, na slajdzie zaokrąglona do `3.98e-09`. Adaptacyjna diagnostyka: `results/bilstm_ig_diagnostics_completion.json`. To odrębne kontrole; nie twierdzimy, że Captum sprawdzono na wszystkich rozdzielczościach adaptacyjnych. Tabela dostępności pochodzi z grup w zweryfikowanych danych wykresów BiLSTM B.

## Slajdy 18-20: SST-2 XAI

Dowody odbioru i statystyk: `results/sst2_xai_import_verification.json`, `results/sst2_xai_statistics_verification.json`, `results/sst2_xai_figures_verification.json`. Właściwe dane: wskazany w ostatnim pliku `statistics_path` z analizą `sst2-common250`. Generator kontroluje SHA-256 źródła. Na slajdach pokazano siedem metod dla treningu 42 i seeda metod losowych 101. Każda krzywa korzysta z tych samych 250 wejść, nie z mieszanki prób 872/250. Przedziały: percentylowy bootstrap 1000 losowań, 95%, punktowo i warunkowo względem checkpointu oraz seeda metody. Krzywe nie agregują zmienności treningów.

## Slajdy 21-28: placeholdery na nowe wyniki Transformerów

Slajdy 21-22: PolEmo2/HerBERT, 23-24: SNLI/DistilBERT, 25-26: CDSC-E/HerBERT. Dla każdego zbioru rezerwujemy osobno usuwanie i maskowanie słów. Slajd 27 zestawia wierność w czterech zbiorach, a 28 kontrasty perturbacji. W obecnej wersji są to wyłącznie miejsca na treść, bez wyników liczbowych, wykresów ani empirycznych wniosków. Przed uzupełnieniem sprawdzamy odbiór całej kampanii, wspólne identyfikatory wejść, checkpointy, seedy i zakres niepewności; dokumentujemy nowe źródła w manifeście. Nie przenosimy wartości ani wniosków ze SST-2 do pozostałych zbiorów. Notatki są instrukcją uzupełnienia, nie gotowym opisem nieotrzymanych wyników.

## Slajdy 29-31: BiLSTM B

Źródła: `results/bilstm_method_comparison_completion.json`, `results/bilstm_method_comparison_analysis.json`, `results/bilstm_method_figures_verification.json`. Dane krzywych: `results/figures/bilstm-methods-9554969945a38ad4/plot_data.json`, sprawdzane po SHA-256. Slajdy wykorzystują B/fastText, seed treningu 42, sześć wspólnych zaakceptowanych wejść każdego zbioru. Metody losowe: seed 101. Tabela wrażliwości pokazuje różnicę IG minus occlusion/delete dla k=20% w p.p. prawdopodobieństwa. Nazwa metody occlusion/delete i perturbacja użyta do jej oceny są oddzielnymi ustawieniami. Brak populacyjnych CI i testów istotności dla celowo dobranej próby B.

## Slajdy 32-33: rzeczywiste mapy atrybucji

Wybrano najkrótsze wejście rangi 0 z kohorty diagnostycznej dla SNLI i CDSC-E, przed interpretacją wyniku. SNLI: pozycja źródłowa 5363, CDSC-E: 78, oba podział `val`. Model B/fastText, trening 42. IG, occlusion/delete, LIME 101 i SHAP 101 korzystają z tej samej pierwotnej klasy docelowej. SNLI: model przewiduje contradiction dla „Trucks racing” i „There are vehicles.”; CDSC-E: neutral dla pokazanej polskiej pary. To predykcje modelu, nie twierdzenia o etykietach wzorcowych. Znak i słowa pochodzą bezpośrednio z zapisanych atrybucji. Natężenie kolorów normalizowane jest przez maksymalny moduł wkładu osobno dla każdej metody, wyłącznie wizualnie. Pełne konteksty, identyfikatory wejść i zadań zawiera manifest źródeł. `eval/bilstm_figure_data.py:verified_comparison` weryfikuje wszystkie surowe rekordy bez wykonywania modeli.

## Slajdy 34-35: ograniczenia i dalsze prace

Slajdy końcowe są przygotowane pod docelowe wystąpienie po uzupełnieniu wyników. Wersja robocza zachowuje jawne placeholdery; nie deklaruje ich wcześniejszego importu. Odbiór trzech kampanii nie jest przedstawiany jako przyszły temat spotkania. Małe porównanie B oraz gotowa aplikacja nie zastępują tych wyników. Nie wnioskujemy o samym efekcie języka, nie utożsamiamy udziału hipotezy z ignorowaniem przesłanki i nie traktujemy zgodności z Captum jako dowodu semantycznej poprawności wyjaśnienia. RQ3, e-SNLI i pełna macierz ablacji pozostają otwarte.
