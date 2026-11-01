# Etap 3 - runner diagnostyczny IG dla B

Podłączono kontrakt statusów do osobnego, wersjonowanego runnera `scripts/run_bilstm_ig_diagnostics.py`. Runner obejmuje pełne 90 przypadków B/PAD na val i domyślnie wykonuje najwyżej jeden nowy przypadek na wywołanie. Przeniesiono wszystkie pięć wyników pilota doprecyzowania bez ponownego liczenia lub selekcji według sukcesu. Rzeczywista próba nowego workera zakończyła się sukcesem; pełna macierz pozostaje niedokończona, a P4 otwarty.

## Zakres i niezmienniki

Plan `results/bilstm_ig_diagnostics_plan.json`, ID `0f1b80c77a2689e94468b2bff74e1981683202318dcfeeb20d54999022ff1f84`, zachowuje pięć wariantów B, trzy seedy i sześć wcześniej zamrożonych wejść val na model. Kolejność to pięć importów, następnie pozostałe przypadki według znanej długości wejścia i ID. Nie dobierano nowych przypadków według ich wyniku numerycznego. Plan wiąże kod runnera i audytu, środowisko, checkpointy, dane, targety oraz źródłowe indeksy i pliki.

Metoda pozostaje identyczna z [pilotem doprecyzowania](Etap3%20-%20pilot%20doprecyzowania%20IG%20BiLSTM.md): CPU float64, PAD, logit oryginalnie przewidzianej klasy, poziomy 256/512/1024/2048/4096, pierwsza dopuszczalna para przy 1024, zupełność 0,01 i stabilność tokenowa 0,001 oraz trzy kontrole implementacyjne. Limit procesu wynosi 180 sekund, wraz z inicjalizacją i kontrolami. Nie zwiększono progów ani budżetów i nie zmieniono produkcyjnego IG. Pomiary walidacyjne nadal nie dają ścisłej gwarancji błędu całki ani pokrycia populacji.

`eval/ig_refinement_audit.py` wiąże wynik z targetem, baseline, pozycją val i liczbą zachowanych tokenów. Ponownie sprawdza surowe sumy, błędy zupełności, kolejne pary, dostępne referencje Simpsona i pierwszy zaliczony poziom. Kontrole precyzji predykcji oraz różnic skończonych sprawdza względem zapisanych wartości liczbowych. Zgodność own/Captum jest oceniana przez zamrożony worker na pełnych tensorach; audyt zachowuje jego jawny boolean, ponieważ sam zapis maksymalnej różnicy nie odtwarza względnego `allclose`.

Każdy plik wiąże atrybucje z run_id i hashem checkpointu, hashem danych, ID i skrótem wejścia, targetem, score, baseline oraz układem zakodowanych pozycji. Wyłącznie `accepted` ma wektor w `outcome.scores`. Niezaliczone wektory pozostają w `result` jako diagnostyka, a widok ilościowy ma `None`. Do comp/suff potrzebne jest jeszcze odwzorowanie tych pozycji na widoczne słowa i kontrola zgodnych perturbacji; ten runner nie oblicza takich metryk ani nie publikuje wyników testowych.

## Wznowienie i zapis

`eval/ig_diagnostic_runner.py` ma blokadę jednego procesu zapisującego, twardy timeout każdego workera, atomowy zapis przypadku oraz indeks SHA-256. Po każdym zapisanym przypadku aktualizuje pięć statusów z pełnym mianownikiem planu, osobno dla wariantów i seedów. Zakończony przypadek, timeout i niepowodzenie numeryczne są terminalnymi wynikami; zwykłe wznowienie ich nie powtarza. Zapisany błąd wykonania blokuje kolejne obliczenia do czasu inspekcji. Uszkodzony output workera jest błędem wykonania, a nie sukcesem lub zwykłą niedokładnością całki.

Jeśli proces zostanie przerwany między atomowym zapisem przypadku i indeksem, runner odzyskuje kompletny, zgodny plik. Zmiana zindeksowanych bajtów, kontekstu lub werdyktu audytu zatrzymuje wznowienie. Nie ma checkpointów wewnątrz pojedynczej kwadratury: przerwana, jeszcze niezapisana próba może wymagać ponownego wykonania. Timeout zachowuje dziennik ukończonych poziomów, lecz nie udaje kompletnego wektora.

Magazyn lokalny to `results/large/bilstm_ig_diagnostics/<campaign_id>/`. Wznowienie wymaga zgodnego zamrożonego kodu, wejść i środowiska. To lokalny runner CPU; nie przydziela Colaba ani GPU i nie zmienia odrębnych eksperymentów Transformerów.

## Uruchamianie

Przygotowanie i import pięciu istniejących wyników, bez nowych obliczeń modeli:

```bash
uv run --no-sync python scripts/run_bilstm_ig_diagnostics.py --prepare --run --max-new-cases 0
```

Następny niewykonany przypadek, z zachowaniem wszystkich zapisanych wyników:

```bash
uv run --no-sync python scripts/run_bilstm_ig_diagnostics.py --run
```

Odczyt aktualnego stanu, bez uruchamiania workerów:

```bash
uv run --no-sync python scripts/run_bilstm_ig_diagnostics.py --status
```

Większy limit dotyczy liczby nowych prób w jednym wywołaniu, niezależnie od ich sukcesu. Przykładowo `--run --max-new-cases 3` wykona najwyżej trzy kolejne próby. `--run --max-new-cases 0` tylko uzgadnia import i indeks. Zmiana limitu kolejki nie zmienia 180 sekund na pojedynczy przypadek. Pełnej pozostałej serii nie uruchomiono w ramach odbioru runnera.

## Rzeczywisty odbiór

Przeniesione wyniki zachowały identyczne payloady i historyczne czasy: dwa `accepted`, jeden `numerical_failure` i dwa `timeout`. Nowy przypadek SNLI B/fastText, seed 42, rank 0, siedem tokenów, przeszedł przy parze 512/1024. Różnica tokenowa wynosi 0,000163748; czas całego nowego workera to 11,18 s na CPU. To pojedyncza próba wykonania, bez prognoz czasu dla całej macierzy lub GPU.

Stan odbioru: sześć prób zapisanych z 90, w tym pięć importowanych i jedna nowa. Łącznie trzy `accepted`, jedno `numerical_failure`, dwa `timeout`, zero błędów wykonania i 84 `pending`. Frakcja zaliczonych względem wszystkich zaplanowanych wejść w częściowym raporcie opisuje bieżącą dostępność, nie ostateczny odsetek niepowodzeń. Dawne wyniki 48/90 stałego Gaussa i 2/5 pilota pozostają bez zmian.

Zweryfikowano wznowienie z limitem zero i odczyt statusu bez zmiany sześciu plików lub indeksu. Regresja: 81 testów przechodzi, Ruff i kontrola białych znaków przechodzą. Testy obejmują rzeczywiste krótkie podprocesy z timeoutem, błędem i brakiem outputu, blokadę drugiego zapisującego procesu, odzyskanie pliku bez indeksu, zachowanie nieudanego importu, kontrolę budżetu i odrzucanie niespójnych wyników.

Mały stan odbioru: `results/bilstm_ig_diagnostics_status.json`. Dowód hashy, importu i wznowienia: `results/bilstm_ig_diagnostics_verification.json`. Pełna ewaluacja XAI, metryki słowne oraz kwalifikacja ilościowego protokołu B pozostają otwarte; ten odbiór nie zmniejsza zakresu modeli, metod ani replikacji.

## Kontynuacja pozostałych przypadków i audyt

Po odbiorze uruchomiono kontynuację wszystkich 84 pozostałych prób przez `--run --max-new-cases 84`, bez zmiany planu, metody lub zapisanych wyników. Proces działa lokalnie na CPU, a postęp zapisuje w tym samym magazynie. Dziennik znajduje się w `results/large/bilstm_ig_diagnostics/<campaign_id>/continuation.log`. `latest.json` jest bieżącym źródłem postępu; wcześniejszy `bilstm_ig_diagnostics_status.json` pozostaje historycznym odbiorem sześciu prób. Aktywna kolejka trzyma blokadę zapisu, dlatego do odczytu w trakcie pracy służy nowy audyt snapshotu, nie drugie uruchomienie kolejki.

Dodano `scripts/analyze_bilstm_ig_diagnostics.py`: odczytuje jedną atomową wersję indeksu, sprawdza tylko wskazane w niej niezmienne pliki i ponownie wykonuje audyt statusów. Może działać równolegle z workerem. Nowy plik zapisany przez workera, ale jeszcze nieobjęty przechwyconym indeksem, trafi do następnego raportu. Raport zawiera hash dokładnie odczytanych bajtów indeksu, pełny mianownik 90, podział wariant/seed, przyczyny niepowodzeń i osobne koszty importowanych oraz nowych workerów. Timeouty są jawnie oznaczone jako obserwacje czasu ucięte limitem.

Raport częściowy w trakcie pracy:

```bash
uv run --no-sync python scripts/analyze_bilstm_ig_diagnostics.py --allow-partial
```

Audyt końcowy, wymagający wszystkich 90 prób:

```bash
uv run --no-sync python scripts/analyze_bilstm_ig_diagnostics.py
```

Oba tryby zapisują `results/bilstm_ig_diagnostics_analysis.json`, ale tylko jawny tryb częściowy dopuszcza `complete=false`. Domyślny audyt odrzuca niedokończoną macierz bez nadpisania poprzedniego raportu. Ukończenie wszystkich prób także nie oznacza przejścia kryteriów wszystkich wejść ani automatycznej kwalifikacji protokołu.

Pierwszy zweryfikowany snapshot kontynuacji obejmuje 11 zapisanych prób: osiem `accepted`, jedno `numerical_failure`, dwa `timeout` i 79 `pending`. Proces nadal pracował podczas tego odczytu; nie jest to raport końcowy. Zachowano hashe sześciu początkowych plików. Testy bieżącego rozszerzenia: 48 przechodzi, w tym odczyt bez blokowania kolejki, ignorowanie niezindeksowanego pliku oraz odrzucenie zmienionego pliku i niezgodnego podsumowania. Dowód uruchomienia i kontroli: `results/bilstm_ig_diagnostics_continuation.json`.

## Końcowy odbiór pełnej macierzy

Seria zakończyła wszystkie 90 prób: 81 `accepted`, pięć `numerical_failure`, cztery `timeout`, zero błędów wykonania i zero oczekujących. Obejmuje pięć niezmienionych importów pilota i 85 zmierzonych przypadków, w tym wcześniejszy odbiór pojedynczego workera. Końcowy audyt bez `--allow-partial` przeszedł; `results/bilstm_ig_diagnostics_analysis.json` ma `complete=true`. To ukończenie diagnostyki, a nie automatyczna kwalifikacja ilościowego protokołu dla wszystkich wejść.

Pięć niepowodzeń numerycznych wyczerpało 4096 punktów bez spełnienia stabilności ostatniej pary: cztery dotyczą SNLI B/scratch (seed 42: 18 i 30 tokenów; seed 43: 18 i 30 tokenów), jedno CDSC-E B/scratch (seed 43, 62 tokeny). Cztery timeouty dotyczą długiego wejścia SNLI o 111 tokenach: B/scratch dla seedów 42/43/44 oraz B/GloVe dla seedu 43. Te dziewięć przypadków pozostaje niedostępnych w widoku ilościowym; nie zastąpiono ich zerami ani inną metodą.

Suma obserwowanych czasów 85 nowych workerów wyniosła 3201,96 s, a mediana 21,47 s. Osobno zachowano historyczne 471,80 s pięciu importów. Są to czasy procesów wraz z inicjalizacją; timeouty są ucięte limitem i nie wyznaczają czasu potrzebnego do ewentualnego sukcesu. Nie jest to porównanie wydajności GPU ani pomiar samej kwadratury.

Sprawdzono hashe wszystkich 90 plików i wznowienie pełnej kolejki z limitem jednej nowej próby: nie uruchomiono żadnego workera, a pliki i indeks pozostały identyczne. Dowód odbioru: `results/bilstm_ig_diagnostics_completion.json`. Historyczne dowody sześciu prób i snapshotu 11 prób pozostają osobnymi zapisami wcześniejszego postępu. Ustawienia produkcyjne, dawne werdykty i pełny zakres badań pozostały bez zmian. Dalsza praca obejmuje odwzorowanie surowych pozycji na widoczne słowa i zgodną ewaluację metryk; P4 pozostaje otwarty.
