# Etap 3 - statusy numeryczne IG

Przygotowano kontrakt jawnych wyników IG i sprawdzono go na 95 zapisanych próbach, bez nowych obliczeń modeli w tym odtworzeniu. Kontrakt zachowuje wcześniejsze kryteria i nie kwalifikuje protokołu globalnie. `eval/ig_outcomes.py` podłączono następnie do osobnego [runnera diagnostycznego B](Etap3%20-%20runner%20diagnostyczny%20IG%20B.md); istniejący runner pełnej ewaluacji, API i format dawnych eksperymentów pozostały bez zmian. P4 nadal wymaga odbioru ilościowego IG dla B.

## Znaczenie statusów

- `accepted`: przypadek zakończony, z jawnym pozytywnym werdyktem wcześniejszego audytu i skończonym niepustym wektorem. Atrybucje mogą wejść do warunkowych metryk diagnostycznych. Status oznacza przejście kryteriów konkretnego protokołu, nie gwarancję ścisłego błędu całki.
- `numerical_failure`: obliczenia zakończone, ale kryteria nie są spełnione. Przyczyny są obowiązkowe. Wektor diagnostyczny pozostaje w surowym archiwum, a w widoku ilościowym ma wartość `None`.
- `timeout`: osiągnięto limit czasu. Wynik ilościowy ma wartość `None`; ostatni ukończony poziom nie jest automatycznie akceptowany.
- `execution_error`: błąd wykonania, osobny od niepowodzenia numerycznego. Wynik ilościowy ma wartość `None`.
- `pending`: przypadek jeszcze niewykonany. Brak zapisanego wyniku także zwiększa tę kategorię w podsumowaniu zaplanowanej próby.

Funkcja `audited_outcome` wymaga już zweryfikowanego werdyktu, a nie zastępuje audytu kwadratury lub tożsamości wejścia. Niespójne statusy, niejawne wartości logiczne, brak przyczyny niepowodzenia i niefinitywne zaakceptowane wyniki są błędem kontraktu. Błąd kontraktu zatrzymuje odczyt; nie staje się sukcesem ani zwykłym niepowodzeniem numerycznym.

## Zasady metryk i porównań

`evaluate_accepted` wywołuje przekazaną funkcję metryki wyłącznie dla `accepted`. W pozostałych statusach zwraca `None`, bez wywołania funkcji. Braku nie zastępujemy zerem, randomem ani inną metodą. Rzeczywista wartość metryki równa zero pozostaje prawidłową obserwacją. Przyszła integracja comp/suff musi dodatkowo związać wejście, checkpoint, target, segmenty, offsety i parametry perturbacji; sam kontrakt wyników tego nie zapewnia.

`summarize_outcomes` używa liczby wszystkich zaplanowanych ID jako mianownika, zachowuje pięć kategorii i odrzuca duplikaty, obce ID oraz mieszanie protokołów. Dla pustego planu pokrycie wynosi `None`. Każdy model, seed i protokół wymaga własnego pokrycia. Metryki obliczone na sukcesach opisują wyłącznie tę podpróbę; nie estymują jakości dla wszystkich wejść.

`paired_accepted_ids` wyznacza przecięcie zaliczonych ID w kolejności planu. Nie wolno porównywać średnich z różnych podprób tak, jakby były sparowane. Oprócz przecięcia nadal raportujemy osobne pokrycie i przyczyny braków każdego warunku. Wspólne ID nie dowodzą zgodności targetów i pozostałych ustawień; to oddzielna kontrola przed porównaniem metryk.

## Odtworzenie na zapisanych przypadkach

Skrypt `scripts/prepare_bilstm_ig_outcomes.py` sprawdza fingerprinty wcześniejszych raportów względem dowodów audytu, indeksy wyników, wszystkie 95 plików przypadków i zgodność ich werdyktów. Następnie odtwarza dostęp do atrybucji przez nowy kontrakt. Test dostępu sprawdza wyłącznie dostępność wektora; nie oblicza comp/suff, jakości wyjaśnień ani nowych atrybucji.

- Stały Gauss B: 90 zaplanowanych, 48 `accepted`, 42 `numerical_failure`, bez timeoutów, błędów i oczekujących. Pokrycie 53,33% dotyczy tej celowo dobranej próby val.
- Pilot doprecyzowania: 5 zaplanowanych, 2 `accepted`, 1 `numerical_failure`, 2 `timeout`. Pokrycie 40% nie jest estymacją dla populacji ani wynikiem całej macierzy B.
- Na pięciu wejściach pilota stały protokół ma 1 sukces, a doprecyzowanie 2. Wspólne zaliczone ID obejmują tylko kontrolę dodatnią. Nie obliczano kontrastu metryk na tym jednym przypadku.

Wynik jest w `results/bilstm_ig_outcome_policy_replay.json`; zawiera osobne protokoły, podział wariant/seed, statusy i przyczyny każdego przypadku oraz fingerprinty źródeł. Nie łączymy obu prób w jeden wskaźnik sukcesu. Surowe wektory niezaliczonych przypadków i historyczne raporty pozostają niezmienione. Regresja obejmuje 62 przechodzące testy, w tym blokadę wywołania metryki dla braków i odrzucanie zmian planu, surowych wyników lub audytu. Ponowny odczyt generuje identyczny bitowo raport. Ruff i kontrola białych znaków przechodzą. Dowód: `results/bilstm_ig_outcome_policy_verification.json`.

## Dalszy odbiór P4

Obsługę braków podłączono do wersjonowanego runnera diagnostycznego B, lecz nie rozwiązuje ona numerycznej dokładności trudnych SNLI. Runner zachowuje pełną planowaną macierz i kontekst surowych atrybucji. Dalszy odbiór obejmuje pozostałe przypadki oraz zgodne odwzorowanie atrybucji na widoczne słowa przed metrykami comp/suff. Pełnego zakresu metod i modeli nie zmniejszono; nowe statusy nie zamykają badań ani oczekujących wyników Transformerów.
