# Etap 3 - walidacja protokołu IG BiLSTM

## Zakres

Plan przygotowano przed wykonaniem porównania protokołów. Obejmuje wszystkie 15 wariantów BiLSTM i końcowe seedy 42/43/44, łącznie 45 checkpointów. Dla każdego zbioru zamrożono 6 unikalnych, niepustych tekstów/par z val, wybranych na równomiernie rozmieszczonych rangach długości tokenizacji BiLSTM. Rangi obejmują najkrótszy i najdłuższy dostępny przykład. Dobór nie używa etykiet, predykcji, poprawności modelu ani wyniku IG. Dla par długość obejmuje obie części i separator; strukturalne tokeny pozostają niezmienione w ścieżce atrybucji.

To celowa próbka stresowa 24 wejść, nie reprezentatywna próbka do estymacji populacyjnej częstości błędów. Nie wymusza równowagi klas. Wszystkie warianty i seedy danego zbioru używają tych samych wejść. Poprzednie trzy przykłady testowe były diagnostyką eksploracyjną; nie wchodzą do nowej selekcji, która korzysta z val. Test nie służy wyborowi baseline ani tolerancji.

## Zamrożone dane i przypadki

- `sst2`: długości surowych wejść [1, 3, 5, 9, 16, 49].
- `snli`: długości surowych wejść [7, 18, 21, 25, 30, 111].
- `polemo2`: długości surowych wejść [40, 76, 106, 133, 168, 708].
- `cdsc_e`: długości surowych wejść [12, 20, 23, 26, 30, 62].

Najdłuższy przykład PolEmo2 ma 708 tokenów i jest obcinany do limitu modelu 256. Pozostałe maksymalne długości wybranego val mieszczą się w limitach odpowiednich modeli. Metadane zachowują pozycję w pliku val, hash zawartości wejścia, rangę długości i fingerprint całego pliku. Duplikaty tekstowe są usuwane przed wyborem rang.

Macierz obejmuje 45 modeli × 6 wejść × 2 baseline = 540 przypadków. Każdy przypadek porównuje dwa całkowania: tolerancja 1e-4 z 16 przedziałami początkowymi i 1e-5 z 32 przedziałami. Łącznie zaplanowano 1080 całkowań. To liczby planowane, nie wykonane.

## Protokół i limity

Baseline PAD i UNK są oddzielnymi wariantami. Cel pozostaje klasą przewidzianą na oryginalnym wejściu, wynik jest logitem, długości i maski są stałe. Obliczenia dotyczą CPU i float64, z kontrolą zgodności oryginalnego logitu float32/64. Metoda to diagnostyczny adaptive Simpson z lokalną kontrolą zupełności; nie zmieniono domyślnego produkcyjnego IG.

Każde całkowanie ma limit 2048 ocen gradientu, a cały proces jednego przypadku limit 180 sekund obejmujący importy, kontrolę wejść, ładowanie modelu i obie tolerancje. Są też skan 257 punktów i kontrole różnicami skończonymi. Limit gradientów dotyczy każdego całkowania, nie sumy całego procesu; liczba unikalnych ocen gradientu całego przypadku jest raportowana osobno. Wyczerpanie precyzji, budżetu i timeout są wynikami kontroli. Pułap 540 × 180 sekund to 27 godzin czasu procesów, a nie estymacja czasu wykonania. Nie ekstrapolujemy czasu dwóch krótkich przypadków na długie teksty ani z CPU na T4.

Przypadek przechodzi kontrolę tylko, jeśli oba całkowania zgłaszają zbieżność, bezwzględny błąd zupełności każdego wynosi ≤ 0.01 logitu, maksymalna różnica atrybucji tokenu między tolerancjami ≤ 0.001, różnica oryginalnego logitu float32/64 ≤ 1e-4, a względna różnica wybranych pochodnych względem różnic skończonych ≤ 0.001. Kryteria pozostają takie jak w poprzedniej diagnostyce. Sam mały błąd sumy nie oznacza powodzenia.

Nawet wykonanie wszystkich 540 przypadków nie zatwierdza automatycznie protokołu. Raport końcowy musi pokazać sukcesy, błędy i koszty według zbioru, wariantu, seedu, baseline i długości, ze wspólnymi mianownikami oraz sparowanym porównaniem PAD/UNK. Nie wykluczamy trudnych przypadków po wyniku. Wybór protokołu pozostaje kolejnym krokiem po ocenie pomiarów.

## Uruchomienie i wznowienie

Plan: [bilstm_ig_validation_plan.json](../results/bilstm_ig_validation_plan.json). To kompletny inwentarz checkpointów, kohort, fingerprintów kodu i 540 identyfikatorów przypadków. Identyfikator planu wiąże źródła, walidację i konfigurację, a job_id także model, przykład i baseline. Zmiana kodu/danych wymaga nowej wersji planu; narzędzie przygotowania odmawia zastąpienia innego istniejącego planu. Zachowaj wcześniejsze plany i ich wyniki.

Status bez wykonywania nowych przypadków:

```bash
uv run --no-sync python scripts/run_bilstm_ig_validation.py --status
```

Ograniczona paczka, automatycznie pomijająca zapisane przypadki:

```bash
uv run --no-sync python scripts/run_bilstm_ig_validation.py --max-new-cases 10
```

Cała kolejka z zapisem po każdym przypadku:

```bash
uv run --no-sync python scripts/run_bilstm_ig_validation.py --all
```

Bez flag kontroler uruchamia jeden nowy przypadek diagnostyczny. Wyniki zapisuje atomowo w `results/large/bilstm_ig_validation/<plan_id>/case-<job_id>.json`, a indeks `latest.json` wiąże pliki z ich hashami. Timeouty i niepowodzenia numeryczne pozostają zapisane i nie są automatycznie powtarzane. Błąd wykonania skryptu zostaje zapisany i zatrzymuje kolejkę do wyjaśnienia. Blokada lokalna chroni przed dwoma kontrolerami dla tego samego planu. Zakończony plik przypadku zapisany tuż przed przerwaniem aktualizacji indeksu może zostać odzyskany po sprawdzeniu kontekstu. Zmienione indeksowane bajty blokują odczyt.

Wznowienie wymaga tej samej zapisanej wersji planu, źródeł, danych, wag i środowiska. Kontroler sprawdza runtime i nie scala automatycznie pomiarów różnych wersji bibliotek/platform. Do innego środowiska trzeba przygotować osobny zakres wyników. Obecny runner jest lokalnym runnerem CPU; nie jest nowym notebookiem ani pakietem Colaba. Nie wymaga powtarzania treningów. Do uruchomienia poza tym komputerem trzeba udostępnić również odtworzone wejście i modele, nie sam plan JSON.

## Co rzeczywiście wykonano

Przygotowano i zweryfikowano plan 540 przypadków. Wykonano dwa przypadki: najkrótszy wybrany CDSC-E, architektura A/fastText, seed 42, baseline PAD i UNK. Oba przeszły pełne kryteria. Każdy trwał około 4 sekund wraz z uruchomieniem procesu i ładowaniem modelu. To kontrola przepływu, nie wynik pełnego porównania i nie estymacja czasu całej macierzy.

W osobnym wywołaniu odczytano status, sprawdzono hashe i potwierdzono brak zmiany dwóch plików przypadków oraz brak nowych obliczeń. Dodatkowo test uruchamia rzeczywisty śpiący podproces, wymusza timeout i potwierdza, że wznowienie go nie uruchamia ponownie. Pozostałe testy obejmują niezależność próbki od etykiet, deduplikację, długości par, niekompletną macierz i modyfikację zapisanych wyników. Łącznie z kontrolami całkowania i IG: 40 passed. Ruff i git diff --check przeszły.

Dowód: [bilstm_ig_validation_preparation_verification.json](../results/bilstm_ig_validation_preparation_verification.json). Na etapie przygotowania wykonano 2/540 przypadków; pełny pomiar zakończono później, jak opisano niżej. Protokół nie został przyjęty, a wcześniejsze wyniki XAI Transformerów są osobnym zakresem.

## Uruchomienie pełnej kolejki

Uruchomiono kontroler z `--all` na CPU. [Dowód uruchomienia](../results/bilstm_ig_validation_launch_verification.json) jest wyłącznie początkowym snapshotem, nie raportem końcowym; zawarte w nim liczniki mogą być starsze niż bieżący stan. Aktualny postęp należy odczytywać z `results/large/bilstm_ig_validation/<plan_id>/latest.json`. Liczba wykonanych przypadków obejmuje także niepowodzenia i timeouty, a powodzenia numeryczne mają osobny licznik. Protokół nie jest automatycznie zatwierdzany.

W trakcie aktywnego kontrolera indeks można czytać bezpośrednio jako JSON. Obecna komenda `--status` uzyskuje tę samą blokadę co kontroler, więc używamy jej po zakończeniu lub przerwaniu procesu. Nie uruchamiaj drugiego kontrolera dla tego samego planu. Po przerwaniu `--all` wznowi brakujące przypadki na podstawie zapisanych wyników. Zakończenie etapu wymaga sprawdzenia końcowego indeksu i analizy wszystkich zapisanych rezultatów; samo uruchomienie kolejki nie zamyka walidacji.

## Zakończenie i analiza

Zakończono 540/540 przypadków: 339 spełniło pierwotne kryteria, 201 nie. Nie było timeoutów ani błędów wykonania. [Raport analizy](Etap3%20-%20analiza%20walidacji%20IG%20BiLSTM.md) porównuje PAD/UNK, przyczyny niepowodzeń i koszty. Protokół nie został automatycznie przyjęty. Następny pomiar powinien kalibrować budżet na małej, ustalonej próbce architektury B; nie powtarzamy pełnej macierzy ani treningów.
