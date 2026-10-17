# Poprawki po review (2026-10-17)

Zakres: separacja danych, komunikaty SNLI, pozycje atrybucji, kodowanie BiLSTM,
historia eksperymentów. Implementacja metod XAI pozostaje w kolejnym etapie.

## Dane i dotychczasowe wyniki

Stary podział SST-2 zawierał 71 rekordów val o tekście występującym też w train.
Nowy loader dzieli **grupy identycznych tekstów**; grupa zawsze trafia w całości
do train albo val. Do stratyfikacji używana jest modalna etykieta grupy
(przy remisie najmniejsza etykieta); oryginalne rekordy i etykiety pozostają
niezmienione. Odsetek walidacji dotyczy grup, więc liczba wierszy może odbiegać
od dokładnie 10%. `summary.json` zapisuje strategię i liczbę grup o sprzecznych
etykietach. To kontrola identycznych tekstów, nie detekcja wszystkich podobnych
lub zawierających się w sobie fraz SST.

Loadery skryptów treningu i strojenia sprawdzają rozłączność wejść train/val/test.
`test_explain` jest celowo podzbiorem testu, więc nie bierze udziału w tej kontroli.
W SNLI wejściem jest cała para, nie sama przesłanka.

Istniejące lokalne dane, checkpointy i zapisane wyniki nie zostały nadpisane.
Stare wyniki zachowują historyczne znaczenie; nie są wynikami poprawionego
podziału. Przed kolejnym pełnym eksperymentem należy odtworzyć dane, strojenie
oraz trening, uruchamiając z katalogu projektu:

```bash
uv run python scripts/prepare_data.py
uv run python scripts/tune_baselines.py
uv run python scripts/train_baselines.py
uv run python scripts/tune_bilstm.py
uv run python scripts/train_bilstm.py
```

Dotychczasowe pliki strojenia bez hashy danych oraz strojenie o niezgodnych
hashach są pomijane z ostrzeżeniem. Trening korzysta wtedy z konfiguracji.
Aby zachować dobrane hiperparametry, trzeba ponownie wykonać strojenie.

## Historia eksperymentów

Każdy trening lub tuning tworzy `results/runs/<run_id>/`:

- `manifest.json`: status, seed, konfiguracja, wersje zależności, commit i lokalny
  status Git, hashe SHA-256 danych/wejść oraz wyjść;
- `source/`: kopia kodu, konfiguracji i lockfile'ów użytych do przebiegu;
- `results/`: metryki, hiperparametry lub wynik strojenia;
- `models/`: checkpointy (dla treningów).

Katalogi przebiegów są ignorowane przez Git. Należy je zachować lub skopiować
razem z danymi; same hashe nie zastępują plików wejściowych.

Po zakończeniu całego przebiegu skrypt publikuje kopie w dotychczasowych
ścieżkach `results/` i `models/`, a plik `<rodzaj>_run.json` wskazuje ich
pochodzenie. Zmiana wejść w trakcie przebiegu blokuje publikację. Błąd podczas
publikacji przywraca poprzednie pliki; nieudany przebieg pozostaje oznaczony
jako `failed`. Mechanizm nie jest transakcją odporną na utratę zasilania ani
koordynatorem równoległych treningów; nie należy publikować dwóch przebiegów
tej samej rodziny jednocześnie.

CSV i nowe checkpointy zawierają wspólny `run_id`; tabela wyników pokazuje ten
identyfikator. Stare CSV są nadal obsługiwane i opisane jako historyczne.
Rejestr API ponownie ładuje model po podmianie checkpointu. Po treningu należy
odświeżyć stronę wyników w przeglądarce.

## Kodowanie par BiLSTM

Trening i predykcja używają wspólnego `neural/encoding.py`. Wersja `balanced_v2`
rozdziela budżet między segmenty i oddaje niewykorzystane miejsce dłuższemu
segmentowi. SEP zajmuje jedno miejsce, także przy pustych segmentach.
Nowe checkpointy zapisują wersję kodowania. Checkpointy bez tego pola używają
`legacy_v1`, aby zachować zgodność z ich treningiem. Poprawa kodowania wymaga
nowego treningu, nie tylko wczytania starych wag.

## Atrybucje i komunikaty

`TokenAttribution` oraz API rozróżniają `kind=token` i `kind=feature`.
Dla tokenu `start` i `end` oznaczają półotwarty zakres znaków w oryginalnym
segmencie, liczony w punktach kodowych Unicode. Dla pary oba segmenty mają
własne pozycje od zera. Agregacja WordPiece przenosi zakresy i nie łączy podsłów
przez granicę segmentów. Token bez pozycji nie jest dopasowywany po treści słowa.

TF-IDF zwraca atrybucje cech (również n-gramów), bez przypisywania im pozycji
pojedynczego wystąpienia. Frontend oznacza unigramowe podświetlenie jako widok
cech; ten sam kolor wszystkich wystąpień nie jest indywidualną atrybucją tokenów.
N-gramy są prezentowane na wykresie. Oryginalny tekst i odstępy są zachowane.

Porównanie pary i modelu tylko na hipotezie opisuje zgodność predykcji dwóch
osobno wytrenowanych modeli. Nie stwierdza przyczynowej zależności od przesłanki.
Test podmiany przesłanki pozostaje w planowanym etapie badawczym.

## Weryfikacja

```bash
uv run pytest
cd web
npm test  # Node.js 22.18+ (natywna obsługa TypeScript w testach)
npm run build
npm run lint
```

Testy treningu wykonują prawdziwe krótkie przebiegi na małych danych w katalogach
tymczasowych. Nie odtwarzają pełnych wyników naukowych projektu.
