# Etap 3 - diagnostyka ścieżki IG BiLSTM

## Co sprawdzono

Badany checkpoint to PolEmo2 scratch, seed 42, odebrany i zweryfikowany po pełnym treningu. Diagnostyka używa trzech ustalonych wierszy testowych 0/1/2, bez wyboru po klasie lub poprawności predykcji. Teksty mają 76, 110 i 289 tokenów; ostatni model obcina do 256. Dla każdego tekstu cel jest stałą klasą przewidzianą dla oryginału. Długości, maski i tokeny strukturalne pozostają stałe. To diagnostyka numeryczna, nie benchmark jakości XAI.

Pierwotny midpoint float32 z baseline PAD dawał dla wiersza 0 błąd zupełności +85.048 przy 128 krokach i -6.576 przy 2048. Po przejściu wyłącznie na float64 błąd 128 kroków nadal wynosi +85.045. Skan 257 punktów ujawnił bardzo wąskie piki pochodnej, m.in. około alpha=0.082, gdzie pochodna kierunkowa przekracza 11900. Sama zgodność własnego IG z Captum nie wykrywa niedokładnego próbkowania całki.

## Kontrola adaptacyjna

Dodano diagnostyczne całkowanie Simpsona wektora wkładów tokenów w float64. Błąd estymowany jest w normie L1 przed zsumowaniem tokenów, aby przeciwne znaki nie ukrywały błędów. Opcjonalna, domyślnie włączona w skrypcie kontrola lokalnej zupełności porównuje całkę na przedziale z rzeczywistą zmianą logitu między jego końcami i wymusza dalszy podział. Nie skaluje atrybucji ani nie dopasowuje ich sumy do logitu.

Wyczerpanie budżetu lub precyzji maszynowej zwraca converged=false i jawny stop_reason. Estymacja Simpsona jest heurystyczna, nie jest ścisłą granicą błędu wszystkich współrzędnych. Dlatego dodatkowo porównujemy dwa budżety/tolerancje i atrybucje każdego tokenu, a gradienty sprawdzamy różnicami skończonymi. Sam błąd sumy nie wystarcza.

Pierwszy estymator bez lokalnej kontroli wykazał ograniczenie: dla wiersza 2 zgłosił zbieżność przy tolerancji 1e-4, choć rzeczywisty błąd sumy wyniósł 0.439. Zachowano [obserwacje screeningu](../results/bilstm_ig_estimator_screening.json); kolejną, kosztowną tolerancję tego niewiarygodnego wariantu zatrzymano. Pełne kontrole PAD i UNK poniżej zostały dokończone.

## Wyniki z lokalną kontrolą

Dla tolerancji 1e-4 i 1e-5 zastosowano niezależne siatki początkowe 16 i 32 przedziałów. Kryterium całej diagnostyki wymaga obu zakończonych całkowań, błędu zupełności ≤ 0.01 logitu, różnicy atrybucji pojedynczego tokenu ≤ 0.001, różnicy logitu oryginału float32/64 ≤ 1e-4 oraz względnej zgodności wybranych gradientów z różnicami skończonymi ≤ 0.001. Kryteriów nie zmieniano po niepowodzeniu dla długiego tekstu.

- PAD, wiersz 0: błędy sumy 2.61895e-06 / 9.76854e-08; oceny gradientu 941 / 1673; zakończenie tolerance_met / tolerance_met; pełne kryterium spełnione.
- PAD, wiersz 1: błędy sumy 1.81351e-06 / 1.79823e-07; oceny gradientu 973 / 1717; zakończenie tolerance_met / tolerance_met; pełne kryterium spełnione.
- PAD, wiersz 2: błędy sumy 0.448371 / 0.31899; oceny gradientu 337 / 389; zakończenie machine_precision / machine_precision; pełne kryterium niespełnione.
- UNK, wiersz 0: błędy sumy 3.5995e-06 / 1.90293e-07; oceny gradientu 217 / 397; zakończenie tolerance_met / tolerance_met; pełne kryterium spełnione.
- UNK, wiersz 1: błędy sumy -4.34909e-06 / -4.68393e-07; oceny gradientu 277 / 497; zakończenie tolerance_met / tolerance_met; pełne kryterium spełnione.
- UNK, wiersz 2: błędy sumy -1.00018e-05 / 4.89056e-07; oceny gradientu 1057 / 1421; zakończenie tolerance_met / machine_precision; pełne kryterium niespełnione.

Dla PAD wiersze 0 i 1 przechodzą obie tolerancje; oryginalny problem wiersza 0 został rozwiązany przy zachowaniu baseline i celu. Dla wiersza 2 lokalna kontrola zatrzymuje się przy alpha około 0.1769017927561262 i szerokościach przedziałów rzędu 1e-17. Zmiana numerycznie obliczonego logitu pozostaje duża. To ograniczenie numeryczne tej ścieżki w float64; nie świadczy samo w sobie o niepoprawności predykcji dla oryginalnego tekstu. Nie oznaczamy tego PAD-IG jako gotowego.

UNK jest oddzielnym eksperymentem: zastępuje leksykalne embeddingi embeddingiem tokenu nieznanego. Nie jest neutralnym sentymentem i definiuje inny kontrast wyjaśnienia niż PAD. Przy tolerancji 1e-4 wszystkie trzy całkowania kończą się poprawnie, a błędy sumy nie przekraczają około 1.01e-5 logitu. Przy 1e-5 długi tekst wyczerpuje precyzję maszynową, mimo małego błędu sumy około 4.89e-7 i zmiany atrybucji pojedynczego tokenu między tolerancjami około 2.29e-6. W rekordzie pozostaje diagnostic_passed=false. To obiecujący kandydat do ustalenia praktycznej tolerancji, nie pełne zatwierdzenie IG dla całego zbioru.

Dla obu ścieżek oryginalny logit float32/64 jest zgodny w wymaganej tolerancji, a wybrane gradienty zgadzają się z różnicami skończonymi. Kontrole te nie dowodzą stabilności całej ścieżki dla innych tekstów, klas lub seedów.

![Ścieżka PAD, PolEmo2 scratch](../results/figures/bilstm-training/bilstm_ig_path_local_control.png)

![Ścieżka UNK, PolEmo2 scratch](../results/figures/bilstm-training/bilstm_ig_path_local_control_unk.png)

Wykresy pokazują wiersz 0 i skan 257 punktów, nie pełny zbiór adaptacyjnych ocen. Skala pochodnej jest symlog. Są też wersje PDF o tych samych nazwach.

## Dowody i odtworzenie

- [Pełna diagnostyka PAD](../results/bilstm_ig_path_local_control_diagnostic.json).
- [Pełna diagnostyka UNK](../results/bilstm_ig_path_local_control_unk_diagnostic.json).
- [Skrypt diagnostyczny](../scripts/diagnose_bilstm_ig_path.py) i [całkowanie](../explain/quadrature.py).

```bash
uv run --no-sync python scripts/diagnose_bilstm_ig_path.py --local-completeness
uv run --no-sync python scripts/diagnose_bilstm_ig_path.py --local-completeness --baseline unk
```

Testy analityczne obejmują wielomiany, wąski pik i znoszące się współrzędne, pik pominięty przez siatkę startową, wyczerpanie budżetu, wartości nieskończone i nierozwiązywalny skok funkcji. Łącznie z testami IG: 33 passed. Ruff i git diff --check przeszły. Oba wykresy PNG sprawdzono wizualnie.

## Co dalej

Domyślne produkcyjne IG, baseline PAD i wcześniejsze eksperymenty pozostają bez zmian. Nie przeliczano treningów, nie zmieniano checkpointów i nie zamieniono dotychczasowych wyników wyjaśnieniami UNK. Pełna ewaluacja IG BiLSTM nie jest jeszcze gotowa: następny krok to jawny wariant protokołu z baseline, tolerancją i limitami kosztu, kontrolowany na większej, z góry ustalonej próbce oraz wszystkich trzech seedach. Nieprzechodzące przypadki muszą pozostać oznaczone jako nieudane. Treningi modeli są kompletne i nie wymagają z tego powodu powtórzenia.

Przygotowano [zamrożoną walidację protokołu IG](Etap3%20-%20walidacja%20protokolu%20IG%20BiLSTM.md): 24 wejścia val, 45 modeli, 540 przypadków PAD/UNK, limity kosztu i wznowienie po każdym przypadku. Sprawdzono dwa przypadki oraz odczyt statusu; pełna walidacja pozostaje do wykonania.
