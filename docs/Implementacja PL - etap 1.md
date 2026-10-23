# Fundament PL — plan implementacji

Specyfikacja: [Plan rozszerzenia PL](Plan%20rozszerzenia%20PL.md). Branch: `codex/polish-extension`. Realizacja w bieżącym checkoutcie na życzenie użytkownika.

Cel tego etapu: przygotowanie polskich danych i kontraktu metadanych bez naruszenia działających modeli EN. Trening i przełącznik języka w UI następują po tym etapie.

## Ograniczenia

- Zachowujemy identyfikatory modeli i pole `task` obecnego API.
- Dodajemy jawne `dataset_id`, `task_type`, `language` i schemat etykiet.
- PolEmo ma cztery klasy; CDSC kierunek pary wymaga jawnej konfiguracji.
- Nie zmieniamy ani nie nadpisujemy istniejących danych, modeli i wyników EN.
- Testy adapterów korzystają z lokalnych danych; nie wymagają Hub ani GPU.

## Zadania i kolejność

- [x] Rejestr datasetów w `common/tasks.py`: SST-2, SNLI, PolEmo2-IN, CDSC-E; nieznany dataset odrzucany.
- [x] Adaptery `data_io/polemo2.py`, `data_io/cdsc_e.py` i wspólne narzędzia PL: mapowanie etykiet, walidacja, powtarzalne próbki, metadane i bezpieczny zapis.
- [x] Oddzielny CLI `scripts/prepare_polish_data.py`: wybór datasetu, rewizja, jawny kierunek CDSC, limit próbek; domyślnie tylko PolEmo.
- [x] API: `/api/datasets`, addytywne metadane modeli/predykcji/metryk, walidacja wejścia według zadania zamiast nazwy zbioru; legacy CSV dalej obsługiwane.
- [x] Konfiguracja i dokumentacja: dane PL i instrukcja uruchomienia, faktyczny status etapu.
- [x] Weryfikacja: nowe testy RED->GREEN, pełny pytest, ruff, kontrola diffu.

## Interfejsy

- `DatasetSpec`: kanoniczne ID, typ zadania, język, etykiety, źródło, dostępność human rationales; `get_dataset(dataset_id)` odrzuca nieznane ID.
- `load_polemo2_splits(...)`, `load_cdsc_e_splits(..., premise_column=...)`: ramki train/val/test/test_explain/test_explain_slow z ID przykładów i kanonicznymi etykietami.
- Stare `ModelSpec.task` nadal identyfikuje dataset. Nowe metadane wyliczane z rejestru; jawne metadane CSV mają pierwszeństwo przed legacy nazwą modelu.

## Najważniejsze ryzyka do sprawdzenia

- PolEmo traktowane omyłkowo jako NLI — test predykcji tekstu PL w API.
- Zamiana plus/minus lub relacji P/H — jawne mapowanie i testy znanych par/etykiet.
- Mały split i próbka wielkości całego testu — bez zbędnego `train_test_split`, poprawna liczebność i deterministyczność.
- Nieznane etykiety/puste teksty/przeciek — odmowa zapisu z komunikatem diagnostycznym.
- Metadane PL wyprowadzone z prefiksu nazwy modelu — test CSV z nieopisowym identyfikatorem modelu i jawnym datasetem.

## Postęp

2026-10-19: branch utworzony; plan szczegółowy zaakceptowany poleceniem rozpoczęcia implementacji. Zakres realizowany bez dodatkowych zależności i bez treningów GPU.

2026-10-19: etap 1 ukończony. Weryfikacja: 72 testy pytest przeszły, ruff check całego repozytorium bez błędów, CLI --help działa. Przeprowadzono testy na lokalnych danych syntetycznych; rzeczywiste korpusy nie zostały jeszcze pobrane ani audytowane. Brak treningów PL i zmian UI. Następny etap: neutralne tryby modeli i TF-IDF PL z integracją UI.
