# Etap 3 - walidacja Gaussa dla całej macierzy B

## Zakres i uruchomienie

Przygotowano i uruchomiono osobny wariant `bilstm_ig_gauss_B_validation_v1`: 5 wariantów B × 3 seedy 42/43/44 × 6 istniejących wejść val = 90 przypadków PAD. Cztery wcześniej zmierzone przypadki Gaussa wykorzystano ponownie po weryfikacji ich hashy, środowiska, danych, modeli i identyczności kryteriów. Pozostało zaplanowanych 86 nowych procesów pomiarowych. Przy uruchomieniu pełna walidacja była w toku; obecny wynik końcowy opisano poniżej. Wstępny snapshot pozostaje dowodem uruchomienia, nie raportem końcowym.

Wszystkie warianty to dwie konfiguracje CDSC-E (scratch, fastText) i trzy SNLI (scratch, GloVe, fastText). Każdy model/seed ma te same sześć stałych rang długości val co w pierwotnej walidacji. Nie dobierano tekstów po etykiecie, poprawności predykcji ani wyniku IG. Ta kohorta jest celową próbą stresową, nie reprezentatywną próbą populacyjną. SST-2 i PolEmo2 nie mają architektury B i nie wchodzą do tych 90 przypadków.

## Zamrożony protokół

Zachowano dokładnie metodę z [czteroprzypadkowego pilota](Etap3%20-%20pilot%20Gaussa%20IG%20BiLSTM.md): CPU/float64, PAD, stała oryginalna klasa celu, reguły Gaussa-Legendre’a 256/1024, Captum przy 256 punktach, niezmienne maski oraz te same progi zupełności, stabilności, pochodnych i zgodności predykcji. Limit 180 sekund obejmuje cały proces workera z kontrolą wejść i ładowaniem modelu. Wersja Captum, środowisko i źródła są sprawdzane przed każdym pomiarem.

Kontrola względem zbieżnego Simpsona jest dodatkowo wykonywana tylko tam, gdzie taki zweryfikowany wynik istnieje. Brak odniesienia jest jawnie zapisany, bez udawania niezależnego potwierdzenia dokładności. Kryterium estymatora Simpsona 1e-5 nie dotyczy nowego wariantu Gaussa. Nie przepisujemy wcześniejszych 339/540 sukcesów ani nie przyjmujemy automatycznie nowego protokołu.

Cztery importowane przypadki są pierwsze w kolejce, pozostałe zachowują kolejność macierzy źródłowej. Import obejmuje wszystkie cztery wyniki, bez filtrowania po sukcesie; test wprost sprawdza zachowanie hipotetycznego niepowodzenia. Źródłowy wynik pozostaje nietknięty, a nowa koperta wskazuje oryginalny pilot, plik i hash. Przy analizie kosztów historycznych czasów czterech importów nie należy utożsamiać z nowym czasem wykonania kolejki.

## Zapis i wznowienie

Każdy zakończony przypadek lub timeout jest zapisywany atomowo do `results/large/bilstm_ig_gauss_B_validation/<pilot_id>/case-<slot>.json`, a indeks `latest.json` wiąże pliki z ich hashami. Niepowodzenia numeryczne nie przerywają kolejki i pozostają w mianowniku 90 przypadków. Błąd wykonania zostaje zapisany i zatrzymuje kontroler do wyjaśnienia. Lokalna blokada uniemożliwia pracę dwóch kontrolerów dla tego samego planu.

Po przerwaniu ponowne `--run` sprawdza zapisane bajty i kontekst, weryfikuje pochodzenie czterech importów oraz pomija wszystkie zapisane wyniki. Bieżący niezapisany przypadek może wymagać ponowienia, ale zapisanych pomiarów nie przeliczamy. Zmiana kodu, kryteriów, źródeł lub środowiska blokuje użycie istniejącego planu; nowy wariant wymaga oddzielnej tożsamości i zachowania starych artefaktów.

Odczyt statusu działa również podczas aktywnego pomiaru. Nie bierze blokady kontrolera, nie zmienia indeksu i weryfikuje hashe z odczytanego atomowego snapshotu. W czasie odczytu kontroler może już zapisać kolejny przypadek, więc wynik jest aktualnym snapshotem, a nie blokującym obrazem całego procesu.

```bash
uv run --no-sync python scripts/run_bilstm_ig_gauss_validation.py --status
```

Wznowienie całej kolejki, gdy nie działa inny kontroler:

```bash
uv run --no-sync python scripts/run_bilstm_ig_gauss_validation.py --run
```

Przygotowanie planu jest odrębną opcją `--prepare`. Plan już istnieje i kolejka została uruchomiona; nie trzeba jej odpalać ponownie do odczytu statusu. Narzędzie bez flag również pokazuje status.

## Wykonana weryfikacja

Testy potwierdzają pełne 90 unikalnych przypadków, 15 par wariant/seed po sześć wejść, wyłącznie B/PAD i obecność czterech źródłowych przypadków bez powtórzeń. Sprawdzono głęboką kopię wyniku i zachowanie niepowodzenia podczas importu oraz odczyt statusu przy utrzymywanej blokadzie kontrolera. Wcześniejsze testy obejmują timeout prawdziwego procesu, brak ponownego uruchomienia zapisanych przypadków, modyfikację bajtów, blokadę drugiego kontrolera i poprawność reguły Gaussa. Łącznie: 57 passed, Ruff i git diff --check.

Rzeczywiście zaimportowano cztery zweryfikowane wyniki, uruchomiono nowe pomiary i odczytano status przez CLI w trakcie aktywnej kolejki. Nowy przypadek przekraczający próg stabilności został zapisany jako niepowodzenie, a kontroler kontynuował pomiary. Nie zmieniano progów po tym wyniku. Liczniki przy uruchomieniu są w dowodzie poniżej; bieżące liczniki należy czytać z żywego indeksu.

## Artefakty i zakończenie etapu

- [Zamrożony plan 90 przypadków](../results/bilstm_ig_gauss_B_validation_plan.json).
- [Dowód przygotowania i uruchomienia](../results/bilstm_ig_gauss_B_validation_launch_verification.json).
- [Kontroler i polecenia](../scripts/run_bilstm_ig_gauss_validation.py).

Po wykonaniu 90 przypadków trzeba zweryfikować inwentarz, odtworzyć werdykty i pokazać pokrycie, typy niepowodzeń oraz koszty według wariantu, seedu i długości. Wynik 4/4 pilota nie zastępuje tej kontroli. Samo zakończenie kolejki nie zatwierdza protokołu. Nie uruchamiano ponownie treningów ani pierwotnej macierzy 540 PAD/UNK. Dla nowych 86 procesów suma limitów to najwyżej 4 h 18 min czasu workerów; jest to pułap budżetu, nie estymacja czasu rzeczywistego.

## Wynik końcowy i decyzja

Zakończono 90/90 przypadków: 48 spełniło kryteria, 42 nie. Nie było timeoutów ani błędów wykonania. [Pełna analiza](Etap3%20-%20analiza%20Gaussa%20B%20BiLSTM.md) rozdziela niepowodzenia stabilności tokenów, zupełność przy obu liczbach punktów, diagnostykę top5 i koszty nowych/importowanych pomiarów. Stała konfiguracja 256/1024 nie zostaje globalnym protokołem B; P4 pozostaje otwarty.
