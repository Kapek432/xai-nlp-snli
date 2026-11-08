# Etap 3 - pilotaż kosztu XAI

Pilot korzysta z wytrenowanych transformerów seedu 42. Dla każdego zbioru wybieramy 10 wejść walidacyjnych według równomiernie rozłożonych rang liczby kanonicznych słów przed ucięciem; remisy rozstrzyga oryginalna pozycja w val. Te same ID otrzymują wszystkie metody. To celowa próba różnych długości, a nie losowa reprezentatywna próba kosztu pełnego zbioru. Nie wybieramy metod według jakości na teście.

## Zakres i pomiar

Siedem metod: random, gradient × input, attention rollout, occlusion, IG Captum, LIME i SHAP. Random/LIME/SHAP używają seedu 101; replikacje 102/103 i treningi 43/44 pozostają w docelowej macierzy. IG ma 50 kroków midpoint, score logit i agregację sum. LIME ma 500 próbek, width 25 i Ridge alpha 1. SHAP ma jawny budżet 2049, Independent z pojedynczym zerowym tłem, identity link i usuwanie słów; zbyt mały budżet nadal jest błędem, bez automatycznego zwiększania. Occlusion używa delete. Ocena comp/suff obejmuje k=1/5/10/20/50 i delete/mask; batch perturbacji to 8.

Każda para dataset/metoda działa w osobnym procesie CPU na Apple M1 Pro (10 rdzeni, 16 GiB RAM), z czterema wątkami intra-op PyTorch. Raport wiąże urządzenie, wątki, wersje, checkpoint, dane, źródła i parametry. Proces ładuje checkpoint i wykonuje jedną predykcję rozgrzewkową. Czas ładowania i warmup są zapisane osobno; pierwszy pomiar metody nadal zawiera narzut jej pierwszego wywołania. Czas wyjaśnienia i czas całej oceny comp/suff zapisujemy oddzielnie przez perf_counter. Są to pomiary CPU; nie są prognozą przepustowości GPU w Colabie.

Pamięć to ru_maxrss: szczyt RSS przez cały czas życia procesu, łącznie z interpreterem, importami bibliotek, ładowaniem modelu i wcześniejszymi wierszami. Na Darwin wynik jest w bajtach, na Linux przeliczamy KiB na bajty. Nie nazywamy tej wartości wyłączną alokacją metody ani osobnym pikiem każdego przykładu. To pomiar pojemności procesu, z możliwą dominacją chwilowego kosztu ładowania. GPU wymaga osobnego pomiaru, z synchronizacją i alokacjami CUDA.

## Artefakty i wznowienie

Pilot wykorzystuje istniejący runner i atomowe checksumowane pliki przykładów. Tożsamość ma osobny cohort_id val-cost-pilot i jawne parametry pilota; wynik jest diagnostic i cohort_complete=false. Nie nadpisuje ani nie zastępuje pełnych prób test_explain/test_explain_slow. Etykiety służą do spójności danych; nie sterują wyborem rang długości.

Każdy zapisany przykład zawiera rzeczywiste wyjaśnienie, comp/suff i cost_measurement. Po wznowieniu zachowujemy oryginalne pomiary ukończonych przykładów; cache nie jest przedstawiany jako nowe szybkie wyjaśnienie. Measurement_run_id rozdziela pomiary różnych wywołań procesu, a podsumowanie pokazuje każdą taką grupę oddzielnie. Ładowanie modelu i warmup przypadają na wywołanie, nie na każdy przykład.

Wszystkie duże historie są w ignorowanym results/experiments. Log każdego izolowanego workera ma osobną nazwę w results/large/cost_pilot_logs. Mały raport koordynatora to results/cost_pilot_summary.json: expected_jobs, complete i lista zweryfikowanych ukończonych jobów; błąd workera zapisuje failed_job oraz pozostawia wcześniejszy postęp. Koordynator odmawia łączenia workerów z różnymi źródłami w jednym przebiegu.

## Uruchomienie

Pełny pilot 4 × 7 × 10:

```bash
uv run python scripts/pilot_explanations.py
```

Tylko wybrany dataset lub metody:

```bash
uv run python scripts/pilot_explanations.py --dataset sst2 --method random grad_x_input attention_rollout
```

Bezpośredni worker z tymi samymi ustawieniami wymaga --cost-pilot --diagnostic --limit 10, a --cohort wskazuje katalog przygotowanego datasetu zawierający summary.json i val.parquet. Nie wskazuje wtedy katalogu XAI. Domyślne --torch-threads w trybie pilota to 4. Inny budżet, count albo liczba wątków ma odrębne ID; wynik nie zostaje po cichu podmieniony.

## Interpretacja

Dla każdego modelu/metody należy oglądać osobne czasy 10 wejść wraz z surową i widoczną długością oraz truncation. Mediana i zakres opisują tę konkretną próbę. Mnożenie średniej z celowo wybranych rang przez rozmiar pełnego zbioru nie daje bezstronnej prognozy czasu. Minima budżetu SHAP i liczba rzeczywistych perturbacji zależą od widocznych słów; addytywność SHAP nie jest kryterium wyboru jego jakości. Pełne porównania metod na wspólnych ID, bootstrap, pozostałe seedy, adapter B i GPU pozostają odrębnymi etapami.

Przy przerwaniu nie raportujemy nieukończonego wyjaśnienia jako ważnego pomiaru; koszt pracy utraconej przed atomowym zapisem nie wchodzi do sum ukończonych przykładów. Koordynator normalizuje ścieżki względem katalogu uruchomienia przed zmianą cwd workera oraz sprawdza rzeczywisty seed manifestu i ukończonej publikacji. Wpis inwentarza opisany jako seed 42 nie wystarcza, jeśli wskazuje manifest innego treningu.

Przebieg używa stałej kolejności metod i jednego pomiaru każdego modelu/wejścia/metody. Rozrzut między 10 długościami nie jest wariancją powtórzeń tego samego pomiaru ani przedziałem ufności przepustowości. Działające w tle procesy systemowe, rozgrzanie i częstotliwość CPU mogą wpływać na czasy; w raporcie zachowujemy obserwowane warunki wykonania.

Implementacja pilota: commit bf3d30f. Dziesięć nowych testów obejmuje ręcznie sprawdzone rangi długości, P/H, niezależność od etykiet, granice liczebności, rzeczywiste małe modele, subprocess, cache, przerwanie/wznowienie, uszkodzone pomiary, względne ścieżki i seed manifestu inny niż etykieta inwentarza. Pełna regresja: 544 testy przechodzą, 3 lokalne skipy CUDA. Lint, CLI --help i git diff --check bez błędów. Dwa problemy wykryte w niezależnym przeglądzie odtworzono testami RED→GREEN i poprawiono przed pomiarami.

Pomiary cache opisują oryginalne wykonania, a nie bieżącą szybkość komputera, na którym je odczytujemy. Przy zmianie sprzętu lub planowaniu niezależnego powtórzenia czasów należy wskazać nowy --results-dir, zachowując poprzednie wyniki. Raport tego pilota dotyczy obserwowanego Apple M1 Pro; samo przeniesienie plików na GPU lub inny CPU nie przelicza czasów.

## Wynik ukończonego pilota

Wszystkie 28 jobów ma 10/10 przykładów: 280 wyjaśnień na 40 wejściach walidacyjnych oraz 2800 rekordów comp/suff. Sprawdzono identyczne ID między metodami, source fingerprints, historie, checkpointy, seedy, budżety i pełny grid metryk. Każdy job ma własną historię i pomiary, bez zastępowania ich czasem odczytu cache. Raporty: results/cost_pilot_summary.json i results/cost_pilot_verification.json.

Mediany czasu jednego wyjaśnienia w sekundach, kolejno IG (50), LIME (500), SHAP (2049), dla tych samych 10 rang długości danego datasetu:

- SST-2: 1,51 s / 0,55 s / 0,85 s.
- SNLI: 1,43 s / 2,26 s / 7,85 s.
- PolEmo2: 4,81 s / 11,71 s / 35,39 s.
- CDSC-E: 2,94 s / 4,79 s / 16,62 s.

Na najdłuższej opinii PolEmo (708 kanonicznych słów przed ucięciem, 423 widoczne wystąpienia) samo occlusion trwało 47,64 s, IG 14,66 s, LIME 44,93 s i SHAP 89,48 s. Najwyższy zarejestrowany peak RSS wyniósł około 2,41 GiB dla procesu SHAP/PolEmo. To RSS procesu z całym jego kontekstem, bez interpretacji jako wyłączna pamięć metody. Metody random, gradient × input i rollout generowały każde pojedyncze wyjaśnienie poniżej sekundy w tej próbie; ich pełny koszt obejmuje też metryki.

Suma zmierzonych czasów wyjaśnień to 1109,88 s, a comp/suff 98,34 s. Te sumy nie obejmują całego czasu koordynatora, uruchamiania procesów, weryfikacji hashy i publikacji. Zróżnicowanie długości oraz narzut metryk są widoczne na osobnych wykresach; nie używamy tych średnich jako liniowej prognozy pełnej próby.

- [Czas wyjaśnień - PNG](../results/figures/cost_pilot/explanation_cost.png) i [PDF](../results/figures/cost_pilot/explanation_cost.pdf).
- [Czas comp/suff - PNG](../results/figures/cost_pilot/faithfulness_cost.png) i [PDF](../results/figures/cost_pilot/faithfulness_cost.pdf).
- [Szczyt RSS procesów - PNG](../results/figures/cost_pilot/process_memory.png) i [PDF](../results/figures/cost_pilot/process_memory.pdf).

Figury obejrzano po renderowaniu. Są lokalnymi artefaktami w ignorowanym results/figures, z SHA-256 w raporcie weryfikacji. Można je ponownie narysować z niezmiennych historii, także po późniejszych zmianach implementacji projektu:

```bash
uv run python report/analysis/cost_pilot_report.py
```

Następne wykonanie: przygotować środowisko ewaluacji Colab z istniejącymi własnymi wagami, wykonać kontrolę CUDA i pilotaż czasów/pamięci GPU przy tych samych ustawieniach, a potem uruchomić pełne szybkie próby oraz wspólne 250 ID wolnych metod. Budżetów i jakości aproksymacji nie uznajemy za zamrożone na podstawie samych czasów. Replikacje, porównania na test_explain, warianty embeddingów/B, dowody IG/LR i API/UI pozostają w planie.
