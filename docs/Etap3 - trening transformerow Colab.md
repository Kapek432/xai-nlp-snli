# Etap 3 - trening transformerów w Colabie

Notebook: [05_colab_train_transformers.ipynb](../notebooks/05_colab_train_transformers.ipynb). Paczka wejściowa: `results/large/transformer_training_input.zip`. Obsługujemy główne przygotowane splity SST-2, SNLI, PolEmo2.0-IN i CDSC-E; jeden zbiór na przebieg notebooka. Najpierw uruchomić SST-2, następnie pozostałe zbiory. Notebook wymaga GPU i nie przełącza treningu po cichu na CPU.

Paczka korzysta z obecnej wersji przygotowania danych. Liczebności train/val/test: SST-2 60610/6739/872, SNLI 50000/9842/9824, PolEmo 5783/723/722, CDSC-E 8000/1000/1000. W szczególności SNLI ma projektowy limit 50000 przykładów treningowych; ocena obejmuje cały przygotowany test. Raport integralności wejścia: `results/transformer_training_bundle_verification.json`.

## Co jest gotowe

`neural/transformer_training.py` wykonuje natywny trening FP32 z AdamW, liniowym schedulerem i warmup, clippingiem gradientu, akumulacją ważoną liczbą przykładów oraz early stopping. Wybór epoki korzysta wyłącznie z val; przy remisie zachowuje wcześniejszą epokę. Przywrócony checkpoint jest oceniany na pełnym train/val/test. Raport obejmuje accuracy, macro-F1, weighted-F1, wyniki klasowe, macierz pomyłek, historię epok i pokrycie wejścia na val/test. Train i val są jedynymi ramkami dostępnymi procedurze dopasowania; test jest otwierany dopiero w części oceny finałowej.

`neural/transformer_experiments.py` i `scripts/train_transformers.py` realizują strojenie, osobne treningi 42/43/44 oraz wznowienie ukończonych prób i seedów. Każdy finalny seed inicjalizuje model od bazy, a nie od zwycięskiego modelu strojenia. Metadane zawierają dane i źródła z SHA-256, przypiętą rewizję modelu bazowego, wersje bibliotek, urządzenie i identyfikatory definicji/runu. Checkpointy mają rolę `fine_tuned`. Własne treningi bazowe nie korzystają z gotowego prototypu SST-2.

Kod przetestowano na małych lokalnych modelach obu architektur i obu typów wejścia, włącznie z rzeczywistą optymalizacją, round-trip checkpointu, odtworzeniem najlepszej epoki, trzema seedami, przerwaniem strojenia i przeniesieniem projektu do nowego katalogu. Pełne treningi pretrained na GPU i ich wyniki jakości oczekują na wykonanie w Colabie. Wcześniejsza weryfikacja CUDA dla BiLSTM/IG nie zastępuje tych treningów.

## Protokół

Konfiguracja znajduje się w sekcji `transformer` pliku `configs/config.yaml`. EN korzysta z `distilbert/distilbert-base-uncased` przy rewizji `12040accade4e8a0f71eabdb258fecc2e7e948be`, PL z `allegro/herbert-base-cased` przy rewizji `50e33e0567be0c0b313832314c586e3df0dc2297`. HerBERT ma architekturę BERT i natywny tokenizer BPE.

- Strojenie: seed 42, 8 kandydatów na zbiór, learning rate 2e-5/5e-5 × weight decay 0/0.01 × dwa limity wejścia. Maksymalnie 3 epoki, patience 2.
- Długości: SST-2 64/128, SNLI 128/256, PolEmo 256/512, CDSC-E 128/256. Kryterium wyboru: accuracy EN i macro-F1 PL. Remisy rozstrzyga wcześniejszy kandydat w zapisanej siatce.
- Finał: trzy niezależne treningi 42/43/44, maksymalnie 5 epok, patience 2, parametry zwycięskiego kandydata. Każdy seed ma własny najlepszy checkpoint według val.
- FP32, microbatch 4, akumulacja 4, nominalny batch 16, warmup 0.1, gradient clipping 1. Ostatnia niepełna grupa jest skalowana przez rzeczywistą liczbę przykładów.

Nie zmniejszamy zbiorów ani siatki w notebooku. Długi przebieg SNLI można rozdzielić między sesje, zachowując ukończone próby. Przerwanej epoki nie wznawiamy od zapisanego stanu optymalizatora; nieukończona próba lub seed zaczyna się ponownie.

## Uruchomienie

1. Otworzyć notebook w Colabie i włączyć GPU.
2. Wgrać wyłącznie `transformer_training_input.zip`. Notebook sprawdza kompletność i hashe przed rozpakowaniem do nowego katalogu.
3. Przy pierwszym uruchomieniu pozostawić `RESTORE_PROGRESS = False`. Przy wznowieniu ustawić `True` i wgrać wcześniejszy `transformer_training_progress.zip` lub pełny eksport z identycznego wejścia.
4. Wykonać instalację zależności i testy. Dwa testy małych modeli muszą faktycznie trenować na CUDA; test prawdziwego tokenizatora HerBERT-a ma wcześniej przygotowany cache. Eksport odrzuca błędy i skipy.
5. Wybrać `DATASET = "sst2"`, zachować seedy 42/43/44 i wykonać strojenie. W przypadku długiego treningu można przerwać komórkę i uruchomić eksport częściowy po przynajmniej jednej ukończonej próbie.
6. Pobrać paczkę postępu, uruchomić finał i pobrać `<DATASET>_training_outputs.zip`, np. `sst2_training_outputs.zip`. Po ukończeniu dowolnego seeda można ponownie wykonać eksport częściowy.
7. Przekazać ZIP do weryfikacji i analizy. W tej samej sesji wrócić do punktu 5 notebooka, zmienić `DATASET` i powtórzyć punkty 5–9 dla pozostałych zbiorów.

Po przywróceniu wyników kod nadal pochodzi z oryginalnej paczki wejściowej. Wznawianie sprawdza kontekst danych, kodu, parametrów, wersji bibliotek i urządzenia, a następnie integralność checkpointów. Zmiana kontekstu wymaga nowego protokołu przez `--no-resume`; najczytelniej zacząć w świeżym środowisku. Wyników z różnych wersji środowiska nie łączymy jako tej samej definicji eksperymentu.

## Polecenia lokalne

Przygotowanie paczki z istniejących danych głównych, bez starych wag i sekretów:

```bash
uv run python scripts/package_colab_transformers.py
```

Trening wymaga CUDA; CPU jest dostępne wyłącznie po jawnym wyborze do kontroli implementacji:

```bash
uv run python scripts/train_transformers.py --dataset sst2 --mode tune --device cuda
uv run python scripts/train_transformers.py --dataset sst2 --mode train --seeds 42 43 44 --device cuda
```

W katalogu projektu rozpakowanym z wejścia w Colabie:

```bash
python scripts/package_colab_transformers.py --export --dataset sst2 --allow-partial --output /content/transformer_training_progress.zip
python scripts/package_colab_transformers.py --export --dataset sst2 --output /content/sst2_training_outputs.zip
```

Eksport pełny wymaga wszystkich trzech seedów, pełnej siatki, testów CUDA oraz zgodnych hashy źródeł, danych, historii i wag. Eksport częściowy jawnie zapisuje liczbę ukończonych prób i seedów; przed zakończeniem strojenia nie deklaruje wyboru parametrów. Archiwum zawiera także indeksy eksperymentów potrzebne do ponownego użycia ukończonych runów. Same dane, checkpointy, duże ZIP-y i pełne historie pozostają poza gitem.

## Następny odbiór

Po zwrocie wyników: kontrola manifestów i checkpointów, odtworzenie predykcji, podsumowanie jakości i zmienności między seedami, analiza truncation i przygotowanie pierwszych rzeczywistych wyjaśnień transformerów. P2 pozostaje otwarty do uzyskania czterech zadań z własnymi treningami i integracji w API. Embeddingi GloVe/fastText, wariant B, pozostałe metody XAI oraz comp/suff pozostają w zaakceptowanym planie.

Kontrola lokalna pakietu: 259 testów przechodzi, 3 testy CUDA są pominięte na CPU. Notebook ma poprawny schemat i parsujące się komórki. 119 plików paczki wejściowej zweryfikowano bajtowo z repozytorium i manifestem SHA-256. Te kontrole nie oznaczają wykonania pełnego treningu pretrained na GPU.

## Odebrane kompletne archiwa

Cztery pliki w /Users/klipiec/Desktop/transformers-results odpowiadają SST-2, SNLI, PolEmo2 i CDSC-E. Sprawdzono strumieniowo SHA-256 wszystkich 955 plików każdego manifestu, zgodność oryginalnej paczki wejściowej, pełne historie i indeksy, testy CUDA bez skipów/błędów, siatkę 8 prób na zbiór i zwycięzcę wybranego na val, trzy końcowe seedy, rewizje źródeł, etykiety i wagi. Wyniki dotyczą pełnych przygotowanych splitów; train SNLI to zadeklarowane 50 000 przykładów, a test 9824. Źródła historyczne porównano z paczką 61c4eb3, uwzględniając późniejszy rozwój P4 w repozytorium.

Średnia i odchylenie standardowe próby między trzema seedami treningu, po przeliczeniu metryk do procentów; nie są to przedziały ufności ani odchylenia bootstrap po przykładach:

- SST-2: test accuracy 90,14% ± 0,41 punktu procentowego; n=872, długość wybrana na val 64.
- SNLI: test accuracy 83,70% ± 0,31 punktu procentowego; n=9824, długość 128.
- PolEmo2: test macro-F1 88,74% ± 0,60 punktu procentowego; n=722, długość 512.
- CDSC-E: test macro-F1 90,68% ± 1,47 punktu procentowego; n=1000, długość 128.

To opis jakości odebranych modeli przy ustalonej selekcji parametrów, bez rankingu metod XAI, testu istotności lub dalszego strojenia na test. Accuracy, macro-F1, weighted-F1, macierze pomyłek, raporty klas, coverage i osobne wyniki wszystkich seedów są zapisane w results/transformer_training_archives_verification.json. Accuracy i macro-F1 sprawdzono także przez ponowne wyliczenie z macierzy pomyłek.

Archiwa po rozpakowaniu zajmują łącznie około 4,36 GiB. Po zwolnieniu miejsca zaimportowano wszystkie 12 checkpointów wraz z modelami/tokenizerami, manifestami i indeksami oraz pełnymi historiami strojenia i selekcji. Lokalne session.json wskazują kompletne seedy 42/43/44. Dokładne ścieżki zapisuje results/transformer_training_local_import.json. Wspólne nazwy dowodów CUDA i manifestów wejściowych z różnych sesji są rozdzielone w results/transformer_training/imported_archives/<dataset>, a mapa oryginalnych i lokalnych ścieżek jest w raporcie importu. Duże historie i modele pozostają ignorowane przez git; oryginalne archiwa i paczka wejściowa nie są modyfikowane.

Pierwsza lokalna kontrola czterech własnych checkpointów seedu 42 na CPU przeszła: po dwa przykłady na model, poprawne etykiety i skończone znormalizowane prawdopodobieństwa, zgodność native/embedding forward (maksymalna różnica 0), batch/single (maksymalna różnica około 1,2e-7). Dla każdego modelu wykonano dodatkowo jeden diagnostyczny job attention rollout na wersjonowanej próbie XAI, comp/suff przy k=0/50/100 i delete/mask, razem 4 wyjaśnienia i 24 rekordy. Zweryfikowano pełne historie jobów i wznowienie z cache. To kontrola implementacji na wytrenowanych modelach, bez pełnej ewaluacji jakości XAI lub ponownej oceny testu dla 12 modeli. Dowód: results/transformer_training_local_verification.json. Kod produkcyjny nie zmienił się podczas odbioru; kontrola obejmowała rzeczywiste archiwa i modele, a git diff --check przeszedł.

Po pełnym imporcie sprawdzono lokalnie wszystkie 12 checkpointów na CPU, po dwa wejścia każdego modelu (24 oceny model-wejście, 8 unikalnych tekstów/par). Wszystkie prawdopodobieństwa i etykiety są poprawne; maksymalna różnica batch/single wyniosła 1.19e-07, a native/embedding forward 0. Pełne historie wszystkich końcowych treningów przeszły kontrolę SHA-256. Rollout pozostaje diagnostycznie sprawdzony na seedzie 42 każdego zadania; pozostałe seedy nie są przedstawiane jako ukończona ewaluacja XAI. Zaktualizowany dowód lokalny: results/transformer_training_local_verification.json.
