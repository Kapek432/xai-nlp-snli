# Etap 3 - bi-encoder B dla SNLI i CDSC-E

## Implementacja

`BiLSTMClassifier` ma teraz jawny parametr `architecture="a"|"b"`. A zachowuje dotychczasowe kodowanie połączonej sekwencji. B korzysta ze wspólnej macierzy embeddingów i jednego współdzielonego BiLSTM, uruchamianego osobno dla przesłanki i hipotezy. Stan rekurencyjny nie przechodzi pomiędzy segmentami. Maskowany mean pooling daje u i v o wymiarze 2h, a klasyfikator otrzymuje konkatenację `u, v, |u-v|, u*v` o wymiarze 8h. Dropout przed klasyfikatorem działa na tej konkatenacji. Jest to wdrożona konstrukcja projektowa; jej jakości względem A nie ustalono jeszcze eksperymentalnie.

Obie architektury korzystają z tego samego tokenizera, słownika budowanego wyłącznie na train, wspólnego limitu długości oraz istniejącej reguły `balanced_v2` rozdzielającej budżet między P/H. W wejściowym układzie nadal rezerwowane jest jedno miejsce na SEP, aby zachować identyczne treści poddawane porównaniu. B używa go wyłącznie do wyznaczenia granicy i usuwa go z obu ścieżek rekurencyjnych oraz poolingu. Nie dodajemy dzięki temu jednego dodatkowego słowa tylko dla B. Architektura B wymaga odrębnego SEP i dokładnie jednej granicy wewnątrz długości oryginalnego wejścia.

Pusty lub w całości obcięty segment ma dokładnie zerową reprezentację. Techniczny zerowy slot umożliwia batchowanie przez packed LSTM, ale maska usuwa jego wynik z poolingu i gradientu wejściowego. Działa także para dwóch pustych tekstów oraz graniczny limit długości 1 pozostawiający tylko SEP. Nie traktujemy tych wejść jako dowodu jakości predykcji; to kontrola poprawności obsługi brzegowych danych.

B ma większą głowę klasyfikacyjną niż A. Runner zapisuje liczbę wszystkich i aktualizowanych parametrów. Wspólna siatka tuningu i liczba epok nie oznaczają identycznej liczby parametrów ani identycznego kosztu czasu.

## Trening, checkpoint i XAI

`train_bilstm` odczytuje `hparams.architecture`, domyślnie A. Wariant B jest dozwolony tylko dla par zdań; wrapper odrzuca jego przypisanie do zadania tekstowego. Wspólny trening i loader embeddingów działają dla scratch oraz pretrained. Struktura batcha treningowego pozostaje zgodna ze starymi wywołaniami: model wyznacza segmenty na podstawie oryginalnych identyfikatorów.

Adapter XAI zapisuje P/H w `AttributionBatch.model_inputs.segment_ids`. Przekazuje tę niezmienną strukturę do forwardu embeddingowego, również przy baseline PAD i interpolacji IG. Granice nie są wyznaczane na podstawie interpolowanych wartości. Bez oryginalnych segmentów forward B odrzuca wywołanie. SEP i padding mają zerowy gradient; słowa OOV zachowują swoje offsety i segmenty. Projekcja słów, truncation i interpretacja pustych segmentów korzystają z istniejącego adaptera.

Checkpoint zapisuje architekturę i identyfikator SEP. Odczyt rzeczywistego starego formatu bez tych pól wybiera A i zachowuje poprzednie wagi oraz predykcje. Odczyt B odtwarza szerszą głowę klasyfikacyjną. Nie skonwertowano dotychczasowych checkpointów A na B i nie dodano pozornie wytrenowanych modeli do UI.

## Runner

Opcja `--architecture b` jest dostępna dla SNLI i CDSC-E. Dla tych zbiorów domyślny wariant nadal wynosi A; dla zadań sentymentu dopuszczalny jest wariant `text`. Wariant, siatka, parametry, źródła, seed i etap uczestniczą w identyfikatorach eksperymentu. A i B mają oddzielne selekcje, historie i checkpointy. Nie współdzielą wyników tuningu.

Plan B bez rozpoczynania treningu:

```bash
uv run --no-sync python scripts/run_bilstm_variants.py \
  --dataset snli --embedding scratch --architecture b --phase plan
```

Tuning i końcowe replikacje po przygotowaniu danych oraz zasobów; poniższe polecenia uruchamiają rzeczywiste obliczenia:

```bash
uv run --no-sync python scripts/run_bilstm_variants.py \
  --dataset snli --embedding scratch --architecture b --phase tune --device cuda

uv run --no-sync python scripts/run_bilstm_variants.py \
  --dataset snli --embedding scratch --architecture b --phase train --device cuda
```

Dla CDSC-E należy zmienić `--dataset cdsc_e`. Przy fastText należy dodać `--embedding fasttext` zamiast scratch oraz `--embedding-config <manifest rzeczywistych wektorów>`. Protokół pozostaje taki jak w [instrukcji runnera](Etap3%20-%20runner%20wariantow%20BiLSTM.md): 16 prób/warunek, val jako źródło selekcji, końcowe seedy 42/43/44 i osobna ocena testu. Zmiana kodu modelu zmienia fingerprint implementacji, więc starsze selekcje nie są automatycznie uznawane za wykonane w nowym kontekście.

## Weryfikacja i ograniczenia

`tests/test_biencoder.py` sprawdza niezależność reprezentacji H od zmiany P, zgodność v z osobnym wywołaniem wspólnego LSTM, dokładną konstrukcję czterech bloków klasyfikatora, brak wpływu embeddingu SEP na predykcję, batchowanie i puste segmenty. Dla SNLI i CDSC-E sprawdza zgodność zwykłej predykcji ze ścieżką embeddingową, niezerowe gradienty obu segmentów, zerowy gradient struktury, offsety powtarzających się słów, truncation i zgodność own/Captum IG przy 16 krokach. Sprawdza również brakującą strukturę, minimalny budżet oraz round-trip B i starszego A.

`tests/test_bilstm_experiments.py` rozszerzono o rzeczywiste małe treningi B dla SNLI i CDSC-E z syntetycznymi wektorami fastText. Sprawdzono tuning, selekcję, finalne replikacje, odrębne checkpointy i wznawianie po kontroli hashy. Testy tego pakietu i dotychczasowych adapterów: 41 passed, 1 skipped (CUDA). Planowanie CLI dla SNLI B wykonano bezpośrednio.

Kontrola końcowa: `uv run --no-sync pytest -q` - 673 passed, 8 skipped (CUDA); Ruff dla zmienionych plików Python i `git diff --check` bez błędów.

Nie wykonano jeszcze dużych treningów A/B ani pomiaru jakości na rzeczywistych zbiorach. Zgodność own/Captum na małym modelu nie zastępuje kontroli zupełności i zbieżności IG dla przyszłych wytrenowanych checkpointów B. Weryfikacja B na CUDA pozostaje do wykonania; nie uruchamiano nowych sesji Colaba. [Rzeczywiste wektory i pokrycie](Etap3%20-%20rzeczywiste%20embeddingi%20i%20pilot%20BiLSTM.md) przygotowano w kolejnym pakiecie; import przyszłych checkpointów do API/UI pozostaje otwarty. Nadal oczekujemy na komplet wyników XAI PolEmo2, SNLI i CDSC-E z dotychczasowych przebiegów Transformerów.
