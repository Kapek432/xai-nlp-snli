# Etap 3 - postęp implementacji

Plan: [Spotkanie 3 - implementacja i materiały](Spotkanie3%20-%20plan%20implementacji%20i%20materialow.md). Zakres i kolejność pozostają zgodne z zaakceptowanym planem; bez harmonogramu kalendarzowego.

**Bieżący odbiór BiLSTM:** pełne treningi 240 tune + 45 final i porównanie klasyfikacji zostały odebrane. Diagnostyka IG B ma 81/90 zaliczonych wejść i dziewięć jawnych braków; porównanie metod zakończyło 1170 rekordów. [Figury i wnioski na spotkanie](Etap3%20-%20figury%20i%20wnioski%20BiLSTM%20B.md) obejmują wspólne wejścia, osobne seedy i kontrolę wizualną PDF. Ilościowy protokół nie został przyjęty globalnie, a pełny odbiór P4/P5 pozostaje otwarty. Dalsze sekcje zachowują historię kolejnych etapów i wcześniejszych ograniczeń.

## Pierwszy odcinek P0: próbki XAI

Zaimplementowano `data_io/explain_subsets.py` i `scripts/prepare_explain_subsets.py`. Z rzeczywistych lokalnych danych przygotowano osobną wersję `data/processed/xai/full_v1/`: SST-2 872/250, SNLI 1000/250, PolEmo2.0-IN 722/250, CDSC-E 1000/250 (pełna próba / zagnieżdżona próba wolnych metod). Konfiguracja rozmiarów, seedu i katalogu jest w `configs/config.yaml`.

Uruchomienie nowej wersji:

```bash
uv run python scripts/prepare_explain_subsets.py --output data/processed/xai/full_v2
# Tylko wybrany zbiór:
uv run python scripts/prepare_explain_subsets.py --dataset polemo2 --output data/processed/xai/full_v2
```

Nie uruchamiać obu przykładów kolejno dla tego samego katalogu: pierwszy przygotowuje wszystkie zbiory, drugi jest alternatywą. Skrypt odmawia nadpisania istniejącego katalogu datasetu. Domyślna wersja to `full_v1`, więc ponowne uruchomienie bez nowego `--output` również odmawia nadpisania.

Każdy dataset otrzymuje dwa pliki Parquet i `manifest.json`: schemat etykiet, ID w kolejności próbki, liczebności klas, SHA-256 wyników i źródeł, seed oraz opis selekcji. `load_explain_subsets` kontroluje hashe, schemat, unikalność ID i zgodność obu prób. Loader nie wymaga późniejszej dostępności pierwotnego katalogu źródłowego.

Zachowano istniejące ID polskich przykładów. Dla EN ID wiąże dataset, pozycję w przygotowanym teście i hash treści z etykietą; manifest dodatkowo wiąże całą wersję źródeł. Utrzymano dokładnie dotychczasową próbkę SNLI-1000 i jej kolejność. Pilotażowe PL 200/50, dane treningowe, checkpointy i ich manifesty pozostają niezmienione.

Audyt identycznych wejść nie wykazał nakładania train/val/test. CDSC-E zawiera dwa powtórzenia wejścia wewnątrz testu; pozostają odrębnymi rekordami o własnych ID w oficjalnym podziale, a ich liczba jest zapisana w manifeście. Nie jest to potwierdzenie niezależności grup źródłowych ani pełny audyt semantycznych duplikatów.

Małe podsumowanie wersji, liczebności i hashy: `results/explain_subsets_summary.json`. Same dane są lokalne i pozostają poza gitem.

Decyzja wykonawcza: wykorzystujemy istniejący deterministyczny sampler stratyfikowany zamiast wprowadzać drugi algorytm. Nowe ID EN obowiązują w wersji próbek XAI; nie przepisujemy dawnych treningów ani danych. Macierz wariantów i siatka ablacji nie są jeszcze zamrożone, więc cały P0 nie jest oznaczony jako ukończony.

## Weryfikacja pierwszego odcinka

- Bazowa regresja przed zmianami: 87 testów przechodzących.
- Regresja po implementacji: `uv run pytest -q` - 100 testów przechodzących. `ruff check` nowych modułów i testów oraz `git diff --check` bez błędów.
- Testy nowego modułu: deterministyczność, zagnieżdżenie, klasy, ID, zachowanie SNLI, blokada nadpisania, przecieki między splitami, niepoprawne etykiety/ID, modyfikacja pliku i CLI.
- Przygotowanie wszystkich czterech rzeczywistych próbek i ponowne sprawdzenie ich hashy, niezmienności źródeł oraz kolejności SNLI.

## P1: słowa, perturbacje i gradienty BiLSTM

Zaimplementowano `WordSpan` i agregację atrybucji według oryginalnych offsetów Unicode, bez zależności od zapisu WordPiece/BPE. Definicja słowa zachowuje dotychczasowe granice tokenizatora BiLSTM: wybrana interpunkcja jest osobną jednostką. Powtórzenia i segmenty P/H pozostają rozdzielone; OOV będący treścią nie jest odrzucany jako token strukturalny. Częściowo widziane słowo jest przycinane do zakresu widzianych podsłów. Dotychczasowy adapter `aggregate_subwords_to_words` pozostaje zgodny z wcześniejszymi wywołaniami.

`common/perturbations.py` udostępnia `input_words`, `perturb_input` i `top_k_indices`. Perturbacje operują na wystąpieniach, zachowują kolejność i odstępy, obsługują delete/mask i usuwanie dopełnienia dla sufficiency. Maska wymaga jawnego znacznika właściwego dla modelu. Przekazanie widocznych spanów odcina niewidziany sufiks, aby usuwanie słów nie odsłaniało fragmentu poza pierwotnym limitem wejścia. Dodatnie k% zaokrąglamy w górę; remisy rozstrzyga kolejność wejściowa. Dostępne są rankingi signed i absolute; ich wybór w eksperymentach pozostaje częścią protokołu P0.

`neural/attribution.py` zawiera `AttributionBatch` i protokół `GradientModel`. BiLSTM udostępnia `encode_for_attribution`, `attribution_embeddings` oraz `attribution_logits`: oryginalne długości i maska poolingu pozostają stałe także dla PAD baseline'u, a separator, padding i syntetyczny UNK pustego wejścia nie podlegają interpolacji. Model pozostaje w eval, z wyłączonym dropout. CUDA ma osobną ścieżkę bez cuDNN podczas różniczkowalnego forward; test GPU został wykonany bez skipa w zweryfikowanym przebiegu Colab na Tesli T4. Zachowano również dokładną alokację starego `legacy_v1`, włącznie z jego historycznymi przypadkami brzegowymi, zamiast zmieniać interpretację checkpointów.

Porównanie z kodem BiLSTM z commitu `e10d6c5` na zapisanych checkpointach SST-2, SNLI, PolEmo i CDSC-E dało zerową różnicę predykcji dla sprawdzonych przykładów. Raport: `results/bilstm_gradient_adapter_verification.json`. To kontrola na CPU, nie dowód zgodności wszystkich możliwych wejść ani weryfikacja GPU. Istniejące 9 testów frontendu, w tym offsetów po emoji, również przechodzi.

## Pierwszy odcinek P4: Integrated Gradients

`explain/ig.py` zastępuje szkielet działającymi implementacjami own i Captum korzystającymi z tego samego całkowania midpoint (`riemann_middle`). Obsługuje logit/probability, stałą klasę docelową, agregację sum/mean/max i widoczne słowa. Predykcja oryginalna jest zapisywana oddzielnie od wybranej klasy wyjaśnienia. Błąd zupełności liczony jest na surowych atrybucjach embeddingów przed agregacją i normalizacją, więc mean/max nie tworzą fałszywego wyniku kontroli. Captum przetwarza punkty ścieżki pojedynczo, zachowując zgodność masek; optymalizacja batchowania pozostaje dalszym zadaniem wydajnościowym.

Testy obejmują model liniowy o znanych atrybucjach, zbieżność na modelu nieliniowym, zgodność obu backendów, jawny target i target wybierany per przykład, zmianę zwycięskiej klasy wzdłuż ścieżki, surową zupełność przy mean/max, wywołanie wewnątrz `torch.no_grad()`, puste wejście i obcięcie BiLSTM. Przeprowadzono niezależny przegląd P1 i IG bez ustaleń wymagających poprawki. Dodatkowa kontrola na GPU została wykonana w Colabie i przeszła lokalną weryfikację importu.

Końcowa regresja tego odcinka: `uv run pytest -q` - 169 przechodzących testów i 1 pominięty test CUDA. Lint wszystkich zmienionych modułów i testów oraz `git diff --check` bez błędów; `npm --prefix web test` - 9 przechodzących testów.

Powtarzalna kontrola rzeczywistych checkpointów:

```bash
uv run python scripts/verify_ig.py
```

Skrypt korzysta z przykładów i kroków diagnostycznych z configu, utrwala checkpointy/źródła przez manifest `ExperimentRun` i publikuje `results/ig_verification.json`, `results/ig_verification_run.json` oraz `results/figures/ig_completeness.png`. Obejmuje po jednym przykładzie konfiguracyjnym dla czterech modeli na CPU i kroki 8/16/32/64. W wykonanym przebiegu maksymalna różnica atrybucji own/Captum była mniejsza niż 1e-6. Błąd zupełności przy 64 krokach był mniejszy niż przy 8 dla każdego przykładu, lecz nie malał ściśle w każdym kroku SST-2. Są to kontrole numeryczne, nie wyniki wierności ani porównanie jakości metod na próbce testowej.

Decyzja wykonawcza: wykonujemy pionowy test P1 -> IG na istniejącym BiLSTM przed dokończeniem macierzy P0, ponieważ pozwala wykryć błędy wspólnego adaptera przed treningami transformerów. Nie zamraża to hiperparametrów eksperymentów ani siatki ablacji na podstawie pokazanych przykładów. Przygotowanie API, odblokowanie funkcji w UI, pozostałe metody i comp/suff pozostają osobnymi pakietami.

## Zweryfikowany import wyników GPU

Zaimportowano wyniki użytkownika z `stage3_gpu_outputs.zip` do `results/gpu_checks/`. Urządzenie: Tesla T4, PyTorch 2.11.0+cu130, CUDA 13.0. Przeszło 77 testów bez błędów i skipów, w tym rzeczywisty backward CUDA. W chwili importu wszystkie 92 pliki paczki wejściowej odpowiadały lokalnej rewizji `e3ec9ac`; zweryfikowano także 65 kopii źródeł, cztery checkpointy, hashe artefaktów oraz zgodność raportu z historią runu. Kod z archiwum nie był wykonywany podczas importu.

Dla czterech modeli wykonano IG przy 8/16/32/64 krokach. Największa różnica atrybucji own/Captum wyniosła 1,43e-6, CPU/GPU 9,54e-7, a różnica prawdopodobieństw CPU/GPU 1,19e-7. Dodatkowo odtworzono lokalnie własne IG przy 8 krokach dla każdego modelu i porównano ze zwróconym odniesieniem CPU; największa różnica około 1,31e-6 mieści się w przyjętej tolerancji. Kontrola zupełności pozostała zgodna z raportowanymi surowymi atrybucjami.

Dowody: `results/gpu_checks/import_verification.json`, `ig_verification_cuda.json`, `ig_verification_cuda_run.json`, `cuda_tests.xml` i `cuda_tests.log`. Manifesty paczki wejściowej i eksportu są zachowane w `results/gpu_checks/provenance/`. Pełna historia runu i figura pozostają lokalnie poza gitem; raporty i hashe są wersjonowane. To potwierdzenie działania adaptera oraz IG w tym środowisku i na tych przykładach, nie pełna ewaluacja jakości XAI ani potwierdzenie przyszłych transformerów.

## P2: wspólny adapter transformerów

Wdrożono `neural/transformer.py` i `neural/transformer_encoding.py`: wspólną predykcję, batchowanie, mapowanie podsłów, gradienty, PAD baseline i pobieranie rzeczywistych macierzy attention. Adapter korzysta z natywnych identyfikatorów i masek tokenizatora, segmentów `sequence_ids`, token-type IDs tam, gdzie model je obsługuje, oraz stałych pozycji. Odmawia przypisania niezgodnego porządku etykiet do datasetu. Checkpoint zapisuje model, tokenizer, limit wejścia i metadane wrappera w nowym katalogu; istniejących checkpointów nie nadpisuje.

Minimalną wersję Transformers w `pyproject.toml` ustawiono na 5.19, zgodnie z przetestowanym interfejsem tokenizerów. Lockfile został zaktualizowany offline bez zmiany wersji zainstalowanych pakietów.

Zweryfikowano konfigurację rzeczywistego HerBERT-a: architektura `bert`, tokenizer BPE. Nie zastępujemy jej założeniem o RoBERTa. Test z prawdziwym tokenizerem zachowuje polskie znaki, powtórzenia i OOV emoji w oryginalnych offsetach Unicode. Testy WordPiece i BPE obejmują oba typy wejścia, obcięcie, puste segmenty, uwagę, gradienty oraz zapis/odczyt.

Przegląd wykrył przypadek normalizatora łączącego słowa przez usunięcie znaku sterującego. Dla transformerów wprowadzono jawną projekcję `word_projection=overlap`: jeżeli jeden token obejmuje kilka wspólnych słów źródłowych, jego ważność dzielimy proporcjonalnie do liczby pokrytych znaków tych słów. Jest to konwencja projekcji, nie unikalna atrybucja wewnątrz embeddingu. Suma ważności pozostaje zachowana; ścisłe dotychczasowe mapowanie BiLSTM pozostaje domyślne. Porównanie pełnej i przyciętej tokenizacji rozróżnia usunięcie akcentu przez normalizator od faktycznego obcięcia podsłowa: w pierwszym przypadku pokazujemy pełne źródłowe słowo, w drugim wyłącznie widziany fragment. Przypadki odtworzono testami przed poprawką.

Kontrola istniejącego gotowego DistilBERT SST-2 na CPU: zerowa różnica logitów natywnych i adaptera, skończone gradienty, sześć warstw prawdziwego attention oraz różnica IG own/Captum około 2,98e-8. Raport z hashami kodu i checkpointu: `results/transformer_adapter_verification.json`. Ten model ma rolę `prototype`; nie oznaczamy go jako własnego fine-tuningu. Polski smoke używa prawdziwego tokenizatora i małego, niewytrenowanego BERT-a - nie jest wynikiem jakości HerBERT-a.

Końcowa regresja pakietu: 227 testów przechodzi, 1 test CUDA jest lokalnie pominięty. Kontrola rzeczywistego tokenizatora HerBERT-a przechodzi przy obecnym lokalnym cache; na czystym środowisku jest oznaczona jako opcjonalna. Przegląd P0 i P2 przeprowadzono niezależnie; poprawiono izolację publikacji wyników i normalizację offsetów. Pełny P2 pozostaje otwarty. Procedury strojenia/treningu wdrożono w kolejnym odcinku opisanym poniżej; własne cztery pełne fine-tuningi EN/PL, ich replikacje na GPU i integracja API pozostają do wykonania.

## Następne pakiety

Wdrożono operacyjny rejestr P0: `common/experiments.py` i `scripts/plan_experiments.py`. Wynik `results/experiment_registry.json` opisuje 25 wariantów i 75 definicji treningów na seedach 42/43/44. BiLSTM NLI porównujemy dla obu A/B i wszystkich właściwych embeddingów, bez GloVe PL. Metody losowe mają seedy 101/102/103, deterministyczne nie otrzymują sztucznych powtórzeń. Identyfikator definicji uwzględnia parametry, a XAI także hash checkpointu i wersję próby; oddzielny run_id rozróżnia ponowne wykonania. Nowe runy z `experiment=` publikują wyniki w osobnym katalogu definicji i odrzucają docelowe ścieżki starszych wyników. Historyczne wywołania bez tego argumentu zachowują dotychczasowy interfejs.

Siatka kandydacka IG ma 72 kombinacje: sum/mean/max, pad/zero/mean_training_embedding, logit/probability i 16/32/64/128 kroków. Nie jest zamrożona: pozostałe baseline'y wymagają implementacji i kontroli na walidacji; pad i zero mogą być identyczne dla konkretnego embeddingu. Rejestr jawnie blokuje oznaczenie siatki jako gotowej do końcowej ewaluacji bez dowodu walidacji. Nie jest to wykonanie 75 treningów ani 72 eksperymentów.

Przygotowano [notebook i paczkę Colab Etapu 3](Etap3%20-%20Colab%20GPU.md). Runner obsługuje jawne CUDA i porównanie z CPU, a wynik trafia do osobnego `results/gpu_checks/`. Eksporter wymaga wykonanego testu CUDA bez skipa i zgodnych manifestów/hashy pełnego przebiegu. Lokalnie sprawdzono kod i ścieżkę CPU; wykonanie GPU w Colabie i weryfikacja pobranego archiwum zostały zakończone.

Kontrola pakietu Colab: 188 testów przechodzi, 1 test CUDA jest lokalnie pominięty; lint i `git diff --check` bez błędów. Notebook ma poprawny schemat i kompilujące się komórki Python. Runner CPU przeszedł kontrolę czterech checkpointów z krokiem diagnostycznym 2 w osobnym katalogu tymczasowym. Walidator eksportu sprawdził również 113 plików historii tego rzeczywistego przebiegu CPU. Przegląd wskazał konflikt z obcym pakietem `tests` i brak kontroli kopii źródeł w eksporcie; oba przypadki odtworzono testami, a następnie poprawiono. Rzeczywiste uruchomienie na GPU zostało następnie potwierdzone importem opisanym w tym dokumencie.

- [ ] Dokończyć P0: rejestr i seedy są wdrożone; pozostaje implementacja brakujących baseline'ów i zamrożenie siatki na walidacji.
- [x] P1: infrastruktura, adapter BiLSTM i CUDA sprawdzone; tokenizery transformerów EN/PL i offsety zostały zweryfikowane w P2.
- [ ] P2: adapter, procedury strojenia/treningu i paczka Colab wdrożone; pozostają pełne treningi na GPU, analiza replikacji i integracja API.
- [ ] P3: embeddingi pretrained i bi-encoder B.
- [ ] P4: IG own/Captum, random, occlusion, gradient × input i LIME są wdrożone; pozostają SHAP, rollout, pełne pilotaże i integracja w aplikacji.
- [ ] P5: comp/suff, runner, wznowienie i warunkowe CI/porównania wdrożone; pozostają pełne eksperymenty i analiza replikacji.
- [ ] P6: prawdziwe porównania w aplikacji, potem materiały spotkania 3.

## P2: procedury strojenia i treningu oraz paczka Colab

Wdrożono `data_io/transformer_splits.py`, `neural/transformer_training.py`, `neural/transformer_experiments.py` i `scripts/train_transformers.py`. Strojenie czyta wyłącznie train/val, wybiera najlepszą epokę i kandydata według accuracy EN lub macro-F1 PL. Pełna siatka ma osiem kandydatów na zbiór. Finał inicjalizuje osobno seedy 42/43/44 od przypiętych baz DistilBERT/HerBERT, przywraca najlepszą epokę val i następnie ocenia pełne train/val/test. Raport zawiera wyniki klasowe, macierze pomyłek i pokrycie val/test. Trening jest FP32 z akumulacją, clippingiem i warmup.

Ukończone próby oraz seedy mają osobne definicje, niezmienne historie, checkpointy i hashe. Wznowienie sprawdza kontekst kodu, danych, parametrów, wersji bibliotek i urządzenia. Indeks postępu jest utrwalany po każdej próbie strojenia i po każdym finalnym seedzie. Testy obejmują rzeczywistą optymalizację małych modeli wszystkich czterech zadań, przywracanie wcześniejszej najlepszej epoki i rozstrzyganie remisów, brak dostępu do testu podczas fit, niepełną akumulację, trzy seedy, odrzucanie zmienionych danych i wag oraz przeniesienie ukończonego projektu do nowego katalogu.

Nowy [notebook treningowy i instrukcja Colaba](Etap3%20-%20trening%20transformerow%20Colab.md) obsługują jeden zbiór na przebieg, kontrolę treningu obu architektur na CUDA, pełną siatkę, trzy finały oraz pobranie pełnych lub jawnie częściowych wyników. Eksporter sprawdza dane, kod, historie, indeksy, wagi, kryterium wyboru i testy CUDA. Częściowy eksport może zachować ukończone próby jeszcze przed zakończeniem strojenia. Paczka wejściowa zawiera cztery główne zbiory, bez starych checkpointów.

To zakończenie implementacji procedur i przygotowania wejścia do GPU; pełne modele pretrained nie zostały jeszcze wytrenowane w tym odcinku. Wyniki małych modeli są kontrolą kodu, nie pomiarem jakości projektowych transformerów.

Weryfikacja tego odcinka: pełna regresja `uv run pytest -q` - 259 testów przechodzi, 3 lokalne skipy CUDA (istniejący BiLSTM i dwa nowe treningi transformerów). Lint zmienionych modułów/testów i `git diff --check` bez błędów. Notebook przechodzi walidację schematu oraz parsowanie wszystkich komórek Python; nie ma zapisanych wyników wykonania. Sprawdzono wszystkie 119 plików rzeczywistej paczki wejściowej z lokalnymi bajtami i SHA-256, obecność 12 głównych splitów i czterech metadanych oraz brak starych wag i `.env`. Archiwum ma około 10 MB. Raport: `results/transformer_training_bundle_verification.json`. Przegląd procedur treningowych i paczki wykonano niezależnie; wykryty regres zapisu postępu przy kolejnym przerwaniu wznowienia odtworzono testem i poprawiono.

## P4: random i occlusion podczas treningów GPU

Zaimplementowano szkielety `explain/random_baseline.py` oraz `explain/occlusion.py` i wspólny kontekst `explain/perturbation_context.py`. Obie metody zwracają `Explanation` z oryginalnymi offsetami Unicode, osobnymi wystąpieniami P/H, pierwotną predykcją, stałym targetem, informacją o obcięciu i czasem. Occlusion oblicza p(target|oryginał) - p(target|perturbacja) dla każdego widocznego wystąpienia, zachowuje ujemne wyniki i ogranicza batch perturbacji. Domyślne usuwanie to delete; mask wymaga jawnego znacznika lub natywnego mask_token tokenizatora. Dawna opcja pad ze szkieletu jest odrzucana: tekstowa podmiana nie oznacza stałej maski PAD.

Random używa lokalnego PCG64 i rozkładu uniform[0,1), z kluczem SHA-256(seed, task, input). Te same wejście i seed dają te same ważności niezależnie od kolejności i wielkości batcha. Model opcjonalny pozwala dopasować widoczne słowa, predykcję i target do IG/occlusion; historyczne wywołanie tylko z tekstem zachowano, ale nie zna ono obcięcia modelu. Przyszły runner musi przekazywać model. W eksperymentach obowiązują seedy 101/102/103 z rejestru; losowa ważność jest rankingiem referencyjnym, nie dowodem dla klasy.

Przegląd wykrył, że obcinanie perturbacji na ostatnim słowie treści usuwało także zachowany dosłowny marker strukturalny, np. końcowy [MASK]. `AttributionBatch.source_prefix_ends` zapisuje teraz granice zachowanych źródłowych tokenów transformera, włącznie z markerami niewchodzącymi do listy atrybucji. `perturb_input(..., visible_ends=...)` zachowuje te fragmenty i nadal wyklucza ukryty sufiks. Dla wejścia bez obcięcia zachowujemy cały oryginalny tekst, w tym końcowe odstępy. Przypadki końcowego markera, segmentu NLI zawierającego wyłącznie marker oraz markera przed obciętym sufiksem odtworzono testami przed poprawką.

Kontrola na czterech rzeczywistych checkpointach BiLSTM: jeden przykład konfiguracyjny na model, random 101/102/103 i occlusion delete/mask z jawnym znacznikiem <unk>. Każdy wynik occlusion porównano z osobnym wywołaniem modelu dla tej perturbacji; największa różnica wyniosła około 2,38e-7. Predykcje po wyjaśnieniu pozostały zgodne. Raport: `results/perturbation_verification.json`; hashe źródeł i checkpointów w `results/perturbation_verification_run.json`. Pełna historia jest lokalna poza gitem. To kontrola implementacji na CPU, nie pełna ocena wierności ani wynik jakości metod. Maska <unk> dla BiLSTM jest jawną podmianą na UNK, a nie maską strukturalną PAD.

Końcowa regresja: 293 testy przechodzą, 3 lokalne skipy CUDA. Nowe testy obejmują analityczne wyniki, zmianę zwycięskiej klasy, jawny target, ujemne spadki, powtórzenia, NLI, offsety, pusty tekst, walidację prawdopodobieństw, seedy, batchowanie i niezmienność globalnego RNG. Testy adapterów obejmują wszystkie cztery zadania na BiLSTM i małych transformerach, zgodność widocznych słów z IG oraz brak ujawnienia ukrytego sufiksu. Lint i git diff --check bez błędów. Niezależny przegląd poprawki markerów nie wykazał kolejnych istotnych problemów.

Paczka treningowa użytkownika i `results/transformer_training_bundle_verification.json` pozostają w wersji źródeł odpowiadającej commitowi `61c4eb3`; nie przebudowano ich podczas bieżących treningów Colaba. Przy późniejszym imporcie wyników źródła należy porównywać z tą paczką i jej manifestem, uwzględniając późniejsze zmiany P4 w repozytorium. Comp/suff na wspólnych perturbacjach wdrożono w kolejnym odcinku opisanym poniżej.

## P5: rdzeń comp/suff

`eval/faithfulness.py` zastępuje szkielet działającym ewaluatorem obu metryk i zachowuje osobne funkcje comprehensiveness/sufficiency. Target jest stały, ranking signed/absolute jawny, top-k korzysta z ceil i stabilnych remisów na widocznych słowach. Wyniki są signed, bez obcinania ujemnych wartości. Comp=0 przy k=0 i suff=0 przy k=100 korzystają z oryginalnego wejścia także po obcięciu. Marker strukturalny, offsety, P/H i granice źródłowe są wspólne z P4. Evaluator wymaga pełnej zgodności widocznych wystąpień; nie traktuje n-gramów jako słów.

Rekordy zawierają metodę/seed, model/run/task, target, k i rzeczywistą liczebność wyboru, ranking, strategię/maskę, bazowe i perturbowane prawdopodobieństwa, comp/suff i wspólny czas przykładu. Powtarzające się tekstowe perturbacje w obrębie przykładu współdzielą predykcję, a rozmiar batcha jest ograniczony. Kontrole dostępnego run_id, datasetu i predykcji odrzucają jawnie niezgodne wyjaśnienia; pełne tożsamości checkpointów i próbek należą do przyszłego runnera.

Testy nowego rdzenia: 38 przechodzących, w tym model analityczny z ręcznymi wynikami, zmiana klasy po perturbacji, jawny target, ujemne wartości, remisy/zera, NLI, puste wejście, walidacja spanów i parametrów, deduplikacja i no-op endpoints. Testy małych adapterów obejmują cztery zadania na BiLSTM/transformerach. Pełna regresja: 331 przechodzących testów, 3 lokalne skipy CUDA; lint i git diff --check bez błędów. Niezależny przegląd rdzenia bez ustaleń wymagających poprawki.

Powtarzalny skrypt `scripts/verify_faithfulness.py` zweryfikował cztery rzeczywiste BiLSTM na pojedynczych przykładach: IG own, occlusion i random, delete/mask oraz k=0/50/100. Wszystkie 72 rekordy porównano z osobnymi predykcjami; największa różnica około 2,98e-7. Raport: `results/faithfulness_verification.json`, manifest: `results/faithfulness_verification_run.json`. To kontrola implementacji, nie próba badawcza ani ranking jakości metod. [Opis użycia i interpretacji](Etap3%20-%20metryki%20wiernosci.md).

P5 pozostaje otwarty. Runner ze wznowieniem i tożsamościami checkpointów/prób wdrożono w kolejnym odcinku; bootstrap, sparowane porównania oraz pełne runy EN/PL pozostają do wykonania. Wyniki oczekujących treningów GPU zostaną wykorzystane po weryfikacji ich paczek; istniejącej paczki wejściowej Colaba nie przebudowano.

## P5: runner z trwałym postępem i wznowieniem

Wdrożono `eval/explanation_runs.py`, `eval/explanation_store.py` i CLI `scripts/evaluate_explanations.py`. Runner obsługuje istniejące scratch BiLSTM A/text oraz własne DistilBERT/HerBERT, metody IG/random/occlusion i oba warianty perturbacji. Seed treningu i hashe checkpointu pochodzą z zakończonego manifestu treningu, run_id/dataset/rola są kontrolowane przy ładowaniu. Tożsamość wiąże cały checkpoint, proof, wersję próby i wybrane ID/treści, target, parametry, seedy, kod i środowisko. Warianty i próby full/slow są rozdzielone. Limit wymaga jawnego diagnostic; n i zakres są zapisane w podsumowaniu.

Każdy przykład otrzymuje atomowo zapisany JSON z SHA-256 treści. Wznowienie najpierw waliduje wszystkie pliki, a potem liczy tylko brakujące ID. Status odbudowuje się z rzeczywistych ukończeń. flock chroni jednego pisarza, a każda próba wykonania ma osobną historię ExperimentRun. Kompletna publikacja zawiera uporządkowane JSONL, średnie per k/strategia i hashe przykładów. Gotowy cache nie wymaga załadowania modelu. Brak końcowego markera publikacji pozwala odtworzyć wynik z ledgeru, a uszkodzenie już zatwierdzonego artefaktu jest odrzucane.

Przegląd wykrył możliwość podmiany wejść między ustaleniem identity a załadowaniem modelu oraz dopisania alternatywnych wag do katalogu checkpointu. Poprawki wiążą fingerprinty odczytanego proof/cohort/checkpointu z manifestem wykonania i ponownie kontrolują pełną mapę plików, także dodane pliki/symlinki, na granicach cache, ładowania i publikacji. Regresje odtworzono przed poprawką. Ścieżka natywnego checkpointu musi odpowiadać jednemu spójnemu katalogowi wyjściowemu treningu.

45 testów runnera przechodzi, w tym przerwanie i wznowienie bez ponownego wyjaśniania ID, cache bez ładowania modelu, izolacja osi, uszkodzenia, równoległy pisarz, przeniesienie katalogu projektu, publikacja i kontrole zmian wejść. Pełna regresja: 376 przechodzących testów, 3 lokalne skipy CUDA. Lint i git diff --check bez błędów; niezależny przegląd poprawek bez dalszych uwag w sprawdzonym zakresie.

Kontrola rzeczywistych BiLSTM: random 101, po dwa przykłady z każdej próby full_v1, k=0/50/100 i delete/mask. W SST-2 przerwano przebieg po pierwszym zapisie, a resume policzyło tylko drugie ID. Kompletne wyniki czterech jobów odczytano potem bez ładowania modelu; sprawdzono historie, hashe, ID i brak duplikatów. Raport: `results/explanation_runner_verification.json`. To 8 przykładów i 48 diagnostycznych rekordów, nie pełna ewaluacja ani wynik porównania metod. Duże katalogi eksperymentów pozostają poza gitem. [Instrukcja i format artefaktów](Etap3%20-%20runner%20eksperymentow.md).

Paczka używana w trwających treningach Colaba pozostaje niezmieniona. Bootstrap i sparowane różnice z zapisanych rekordów wdrożono w kolejnym odcinku, z rozdzieleniem zmienności między przykładami od zmienności między seedami treningu i wyjaśnienia.

## P5: warunkowy bootstrap i sparowane różnice

Wdrożono `eval/bootstrap.py`, `eval/published_jobs.py`, `eval/explanation_statistics.py` i CLI `scripts/analyze_explanations.py`. Numeryczny rdzeń tworzy percentylowe przedziały średnich i A−B z lokalnym PCG64 oraz ograniczonym batchem resampli. CI pozostają punktowe i warunkowe na ustalony checkpoint/seed wyjaśnienia. Seedy treningu i metody są osobnymi jobami, nie dodatkowymi niezależnymi przykładami. Nie estymujemy w ten sposób wariancji między seedami ani klastrów źródłowych; założenie iid przykładów jest zapisane w raporcie.

Porównania metod wymagają zgodnego modelu/proof, źródłowej próby, targetu, metryk i środowiska. Różnice są parowane po wspólnych ID z kontrolą treści, etykiety i targetu. Domyślnie zestawy ID muszą być identyczne; jawne intersection pokazuje n obu stron, n wspólne i pominięte ID. Nie ma p-value ani automatycznego zwycięzcy; przedziały nie są skorygowane względem wielu porównań. Wyniki diagnostic wymagają opt-in i zachowują diagnostyczny zakres całej analizy.

Analiza korzysta wyłącznie z ukończonych, zweryfikowanych JSONL i historii, bez modelu i ponownego liczenia XAI. Rekonstruuje tożsamość, kontroluje checksumy i spójność próby/metryk. Implementacja jest hashowana przed resamplingiem, a publikacja ma blokadę procesu. Obie poprawki po przeglądzie odtworzono testami RED→GREEN. 42 testy numeryczne/integracyjne przechodzą; obejmują również stałą sparowaną deltę, ręczne losowanie, znaki CI, kolejność ID, RNG, intersection i brak poolingu seedów. [Użycie i metodologia](Etap3%20-%20bootstrap%20i%20porownania.md).

Rzeczywista kontrola odczytała wcześniejsze cztery joby BiLSTM z 8 przykładami EN/PL: 48 CI i 48 testów A−A, wszystkie własne różnice i granice równe zero. Analiza nie otwierała checkpointów/danych źródłowych i nie generowała wyjaśnień. `results/bootstrap_verification.json` zawiera ID, liczebności, seed/bootstrap settings, hash raportu i wynik weryfikacji historii. Pełny raport jest lokalny i ignorowany w `results/statistics/`. To diagnostyka pipeline’u, nie badawcze porównanie jakości na pełnej próbie.

Końcowa regresja tego pakietu: 418 testów przechodzi, 3 lokalne skipy CUDA; lint, CLI --help i git diff --check bez błędów. Niezależny przegląd potwierdził matematykę i poprawki publikacji. Paczka bieżącego treningu Colaba pozostaje niezmieniona. Infrastrukturę P5 uznajemy za wdrożoną; duże runy i analiza rzeczywistych replikacji nadal wymagają wykonania zgodnie z pełnym zakresem.

## P4: gradient × input i LIME

Zastąpiono szkielety `explain/grad_x_input.py` i `explain/lime_expl.py`. Gradient × input różniczkuje wyjście oryginalnego embeddingu, mnoży po współrzędnych, wyklucza strukturę i korzysta z tej samej projekcji słów co IG; obsługuje logit/probability, target i sum/mean/max, bez akumulacji gradientów parametrów. Nie raportuje zupełności IG. LIME używa LimeBase i ważonej Ridge na binarnych cechach pojedynczych wystąpień, z oddzielnymi P/H, powtórzeniami i oryginalnymi offsetami. Sąsiedztwo i regresja mają jawne ustawienia i lokalny RNG; metadane obejmują R², intercept, lokalną predykcję, hash sąsiedztwa i liczbę rzeczywistych zapytań.

Obie metody działają z comp/suff i runnerem. Gradient × input jest deterministyczny, LIME wymaga seedu 101/102/103. Score/agregacja lub parametry próbkowania/kernela/Ridge/maski i wersje bibliotek są związane z tożsamością cache. Przegląd wykrył marker metody niepotrzebnie przenoszony do protokołu delete-only; rozdzielenie poprawiono i zweryfikowano e2e dla LIME i occlusion. Metody i integracja przeszły niezależny przegląd.

44 testy metod przechodzą, w tym analityczna pochodna i niezależny wzorzec Ridge, ujemne współczynniki, target, struktura/obcięcie, powtórzenia i NLI, seed/RNG oraz rzeczywiste małe adaptery wszystkich czterech zadań. Runner ma 55 przechodzących testów z nowymi metodami, parametrami, wersjami i wznowieniem. [Opis i użycie](Etap3%20-%20gradient%20i%20LIME.md).

Rzeczywiste kontrole BiLSTM full_v1: po dwa przykłady dla czterech zbiorów, gradient × input oraz LIME seed 101 z 32 próbkami, width 25 i alpha 1. Osiem jobów dało 16 wyjaśnień i 96 rekordów comp/suff, wznowienie z cache i 4 sparowane analizy diagnostyczne. Raport: `results/gradient_lime_verification.json`; duże artefakty pozostają lokalnie. To kontrola implementacji na 8 unikalnych przykładach, nie pełna próba ani ranking jakości. Paczka bieżących treningów Colaba nie zmieniła się.

Końcowa regresja pakietu: 472 testy przechodzą, 3 lokalne skipy CUDA. Lint, CLI --help i git diff --check bez błędów. Metody oraz integrację sprawdzono niezależnie; nie zmieniano zależności ani lockfile. Pozostają SHAP i attention rollout, pomiar kosztu na zróżnicowanych przykładach, embeddingi/A-B oraz pełne runy i integracja API/UI zgodnie z planem.

## P4: SHAP i attention rollout

SHAP używa rzeczywistego PermutationExplainer z Independent i pojedynczym zerowym tłem binarnych wystąpień. Wspólne delete/mask zachowuje P/H, powtórzenia, strukturę i granice widocznego źródła. Stała probability klasy, signed wyniki, jawny seed/budżet/cykle, baza i residual addytywności są zapisywane w metadanych. Budżet poniżej 2*n+1 jest odrzucany, bez cichego zwiększenia. Rollout używa natywnych eager attention, średniej po głowach, residual identity, normalizacji i mnożenia od dolnej warstwy, z odczytem CLS. Struktura uczestniczy w propagacji; nie normalizujemy ponownie samej treści. Wariant jest class-independent i wymaga transformera.

Runner i CLI obsługują obie metody, kontrolują seedy i parametry oraz rozdzielają cache/wznowienie. Niezależny przegląd wskazał wcześniejszy błąd źródłowych spanów obejmujących dosłowny marker good<mask>film. Po odtworzeniu testem RED adapter transformera otrzymał source_words podzielone wokół rzeczywistych spanów markerów; wszystkie metody i metryki korzystają z jednego podziału. Dwanaście przypadków regresyjnych sześciu metod EN/PL przechodzi. Dodano też funkcjonalną kontrolę seedu na interakcji trzech cech.

Rzeczywista diagnostyka SHAP: cztery zapisane BiLSTM, po dwa przykłady full_v1, seed 101, budżet 1025, razem 8 wyjaśnień i 48 rekordów comp/suff; wznowienie, historie i fingerprinty oraz analiza bootstrap zweryfikowane. Rollout osobno: 8 wyjaśnień i 48 rekordów na natywnych małych losowych transformerach czterech zadań; to sprawdzenie implementacji, bez deklaracji jakości fine-tuningów GPU. Dowód: results/shap_rollout_verification.json. [Opis i użycie](Etap3%20-%20SHAP%20i%20rollout.md). Duże artefakty są lokalne i ignorowane; ZIP bieżącego treningu Colaba pozostał bez zmian.

Końcowa regresja: 534 przechodzące testy, 3 lokalne skipy CUDA; lint zmienionego kodu, CLI --help i git diff --check bez błędów. Niezależny przegląd zakończono z poprawką spanów odtworzoną testem RED→GREEN i pełną regresją. Metody mają 42 testy, runner 63, a regresja sąsiadujących markerów obejmuje 12 przypadków. Nie zmieniano zależności, lockfile ani paczki treningowej Colaba.

## P2: odebrane własne fine-tuningi EN/PL

Zweryfikowano wszystkie cztery ZIP-y z katalogu /Users/klipiec/Desktop/transformers-results: po 8 prób strojenia na val i trzy końcowe treningi 42/43/44, razem 32 próby oraz 12 checkpointów. Kontrola objęła każdy plik manifestu i wagi, źródła z zamrożonej oryginalnej paczki, historie/indeksy, dane i pełne liczebności splitów, wybór hiperparametrów, CUDA testy bez skipów, etykiety i rewizje modeli. Metryki accuracy/macro-F1 odtworzono z zapisanych macierzy pomyłek. Raport zawiera wszystkie wyniki per seed i opisowe średnie/SD: results/transformer_training_archives_verification.json. [Podsumowanie jakości i zakres importu](Etap3%20-%20trening%20transformerow%20Colab.md).

Po zwolnieniu miejsca lokalnie zaimportowano kompletne historie i wszystkie 12 checkpointów seedów 42/43/44, wraz z pełnymi historiami strojenia i selekcji. Wszystkie session.json mają komplet trzech seedów; dowody CUDA z różnych sesji przechowujemy oddzielnie według datasetu. Raport dostępności: results/transformer_training_local_import.json. Modele i duże historie pozostają poza gitem, a oryginalne ZIP-y zachowano. P2 ma rzeczywiste wyniki GPU, ale integracja w API/UI, porównania z baseline'ami, pełna ewaluacja XAI i dalsze zakresy planu nadal wymagają wykonania.

Pierwsza lokalna kontrola czterech własnych checkpointów seedu 42 na CPU przeszła: po dwa przykłady na model, poprawne etykiety i skończone znormalizowane prawdopodobieństwa, zgodność native/embedding forward (maksymalna różnica 0), batch/single (maksymalna różnica około 1,2e-7). Dla każdego modelu wykonano dodatkowo jeden diagnostyczny job attention rollout na wersjonowanej próbie XAI, comp/suff przy k=0/50/100 i delete/mask, razem 4 wyjaśnienia i 24 rekordy. Zweryfikowano pełne historie jobów i wznowienie z cache. To kontrola implementacji na wytrenowanych modelach, bez pełnej ewaluacji jakości XAI lub ponownej oceny testu dla 12 modeli. Dowód: results/transformer_training_local_verification.json. Kod produkcyjny nie zmienił się podczas odbioru; kontrola obejmowała rzeczywiste archiwa i modele, a git diff --check przeszedł.

Po pełnym imporcie sprawdzono lokalnie wszystkie 12 checkpointów na CPU, po dwa wejścia każdego modelu (24 oceny model-wejście, 8 unikalnych tekstów/par). Wszystkie prawdopodobieństwa i etykiety są poprawne; maksymalna różnica batch/single wyniosła 1.19e-07, a native/embedding forward 0. Pełne historie wszystkich końcowych treningów przeszły kontrolę SHA-256. Rollout pozostaje diagnostycznie sprawdzony na seedzie 42 każdego zadania; pozostałe seedy nie są przedstawiane jako ukończona ewaluacja XAI. Zaktualizowany dowód lokalny: results/transformer_training_local_verification.json.

## P4/P5: ukończony pilotaż kosztu XAI na wytrenowanych transformerach

Wdrożono tryb --cost-pilot istniejącego runnera oraz scripts/pilot_explanations.py, który uruchamia osobny proces CPU dla każdej pary dataset/metoda. Źródłem jest val, a wybór 10 rang długości nie korzysta z etykiet. Siedem metod czterech własnych transformerów seedu 42 dało 28 kompletnych jobów, 280 wyjaśnień na 40 wejściach oraz 2800 rekordów comp/suff. Losowe metody mają seed 101, IG 50 kroków, LIME 500 próbek i SHAP 2049 ocen; batch8, k=1/5/10/20/50, delete/mask. Sprawdzono wspólne ID i pełne historie. To pilot kosztu walidacyjnego na CPU, bez promocji do pełnych wyników testowych lub zastąpienia pozostałych seedów.

Czasy wyjaśnienia i metryk są osobne; model load/warmup mają własny zapis, a RSS jest high-water całego procesu. Wznowienie zachowuje oryginalne pomiary oraz oddzielne invocation IDs. Na Apple M1 Pro z czterema wątkami intra-op najdłuższe SHAP trwało 89,48 s, a najwyższy peak RSS procesu około 2,41 GiB. Długie opinie PolEmo potwierdzają potrzebę pomiaru we właściwym środowisku GPU przed pełną macierzą; nie przeliczamy celowej próbki na bezstronną prognozę pełnych czasów.

Dowody: results/cost_pilot_summary.json i results/cost_pilot_verification.json. [Opis, wyniki i figury](Etap3%20-%20pilot%20kosztu%20XAI.md). Sześć plików figur PNG/PDF jest lokalnych i ignorowanych; report/analysis/cost_pilot_report.py odtwarza je z weryfikowanych historii. Kod pilota zapisano w bf3d30f; pełna regresja 544 passed / 3 skipped CUDA, Ruff i git diff --check bez błędów. Niezależny przegląd zakończono po poprawkach względnego cwd i rzeczywistego seedu, odtworzonych testami RED→GREEN. Modele, dane i oryginalne paczki Colaba nie zmieniły się.

## P4/P5: paczki i notebook pełnej ewaluacji XAI na GPU

Przygotowano cztery osobne paczki wejściowe z kompletem 12 własnych checkpointów i historiami, potrzebnymi danymi oraz aktualnymi źródłami. Notebook `notebooks/09_colab_xai_drive_resume.ipynb` prowadzi przez rzeczywistą kontrolę CUDA, siedmiometodowy pilot 10 wejść val oraz 18 szybkich i 21 wolnych jobów dla każdego zbioru. Macierz obejmuje trzy seedy modeli i trzy seedy metod losowych; szybkie metody używają pełnych prób, wolne wspólnych 250 ID. To pierwsza konfiguracja ewaluacyjna, bez zamknięcia ablacji, embeddingów/B ani pozostałych rodzin modeli. [Instrukcja i wznowienie](Etap3%20-%20ewaluacja%20XAI%20Colab.md).

Runner mierzy czas CUDA z synchronizacją i peak allocated/reserved, oddzielając VRAM od RSS hosta. Domyślnie notebook wykonuje całą fazę bez ręcznego powtarzania komórek i pozwala pobrać częściowy ZIP bez wag. Eksport i odtworzenie kontrolują pochodzenie, bezpieczne ścieżki, checksumy przykładów i listę oczekiwanych ID; kompletność wymaga zgodnego kontekstu bibliotek/urządzenia, kontroli CUDA, pilota oraz wszystkich 39 jobów badawczych. Zmiana typu GPU lub wersji bibliotek nie promuje poprzedniego pilota do nowego środowiska.

Kontrola lokalna: 568 testów przechodzi, 8 testów CUDA pominiętych; Ruff i git diff --check bez błędów. Testy obejmują przenośność rozpakowanej paczki, częściowy eksport/wznowienie, uszkodzenia i ochronę kodu/wag oraz komórki eksportu notebooka. Po niezależnym przeglądzie odtworzono i naprawiono testami RED→GREEN kontrolę hasha oczekiwanej listy przykładów nieukończonego joba. Dowód rzeczywistych czterech archiwów: `results/xai_colab_bundle_verification.json`. Nowe kontrole i pełne przebiegi CUDA wymagają uruchomienia w Colabie; lokalna budowa paczek ich nie zastępuje. P4/P5 nadal pozostają otwarte do odebrania wyników i analizy replikacji.

## P5: kompletna pierwsza ewaluacja SST-2 odebrana z GPU

Zweryfikowano i zaimportowano `sst2_xai_outputs.zip` z katalogu użytkownika: 25 715 plików, zgodne zamrożone wejście, trzy checkpointy 42/43/44, rzeczywiste próby, kopie źródeł, pełne historie, 7 przechodzących testów CUDA bez skipów oraz kontrola modelu na Tesli T4. Wszystkie 39 jobów badawczych i 7 jobów walidacyjnego pilota są ukończone w zgodnym środowisku. Badawcze 20 946 wyjaśnień dotyczą 872 unikalnych wejść z zagnieżdżoną próbą 250; nie są niezależnymi tekstami. Pilot ma osobne 70 wyjaśnień. Zachowano jedną wcześniejszą przerwaną próbę IG, bez dublowania publikacji. Dowód: `results/sst2_xai_import_verification.json`.

Na CPU, bez ponownego generowania XAI, policzono 780 warunkowych przedziałów i 600 sparowanych przedziałów dla 30 kontrastów metoda minus random. Każdy kontrast zachowuje checkpoint i seed treningu; seedy metod są oddzielne, a fast-slow używa jawnego intersection na 250 ID. Bootstrap: 1000 resampli, seed 42, punktowe CI 95%, bez poolingu seedów i korekty wielokrotnych porównań. Zweryfikowano liczebności, pominięte ID i pełną historię analizy. Indeks: `results/sst2_xai_statistics_verification.json`. [Zakres, czasy i ograniczenia](Etap3%20-%20wyniki%20XAI%20SST2.md). To pierwsza pełna konfiguracja SST-2; pozostałe zbiory, ablacje, warianty i integracja pozostają otwarte. Trwały automatyczny zapis kolejnych sesji wdrożono w następnym odcinku opisanym poniżej.

## P5: automatyczny trwały postęp przez Colab CLI

Wdrożono lokalny kontroler `scripts/run_colab_xai_cli.py`, zewnętrzny wrapper `scripts/colab_xai_remote.py` i magazyn `scripts/colab_xai_backups.py`. Jedno uruchomienie prowadzi check → pilot → pełną macierz, domyślnie zapisując kopię po najwyżej 20 minutach obliczeń i dodatkowym czasie eksportu/transferu. Przed eksportem zatrzymuje własną grupę procesów, także osieroconego workera po awarii lidera. Części plików po 32 MiB i kompletny ZIP są sprawdzane sumami; nowy plik nie zastępuje dobrej kopii przed walidacją. Zachowywane są dwie ostatnie kopie, z kontrolą niezmienności zapisanych przykładów także wewnątrz nieukończonego joba.

Wznowienie używa zgodnego zamrożonego inputu i środowiska, nie nadpisuje nowszego projektu w istniejącej VM starszym ZIP-em i nie zmienia parametrów badań. Kontroler nie przydziela kolejnego GPU ani nie kupuje jednostek; korzysta ze wskazanej sesji. Komputer lokalny musi działać i mieć sieć. Możliwa strata obejmuje pracę od ostatniej ukończonej kopii; bieżący fragment/transfer nie jest gwarantowany. [Uruchomienie, wznowienie i ograniczenia](Etap3%20-%20trwaly%20postep%20Colab%20CLI.md).

Przegląd wskazał dwa przypadki utraty postępu: osierocone dzieci procesu i rotację kopii przy identycznych licznikach jobów, ale mniejszym postępie przykładów. Oba odtworzono RED→GREEN. Rzeczywista próba CPU Colaba ujawniła brak przekazywania stdout podprocesu do strumienia notebooka; poprawkę odtworzono testem, a transport ponownie sprawdzono na żywym backendzie. SST-2 zaimportowano do nowego magazynu jako identyczną bitowo kompletną kopię, bez ponownego liczenia. Lokalne plany zweryfikowały wejścia PolEmo, SNLI i CDSC-E. Nie deklarujemy pełnego przebiegu nowego sterownika na GPU.

Końcowa regresja kontrolera CLI: 586 passed / 8 skipped CUDA; 15 testów nowego workflow, Ruff i git diff --check przechodzą. Raporty: `results/xai_cli_workflow_verification.json` i `results/xai_cli_transport_verification.json`. Duży download na żywym CPU zablokował błąd DNS, więc pozostaje jawnie niezweryfikowany; mały roundtrip przeszedł, a własne sesje CPU zakończono. Wszystkie cztery stare paczki wejściowe zachowały oryginalne SHA-256.

## Praca równoległa: integracja aplikacji i oczekujące wyniki GPU

Aktualne zadanie lokalne: integracja trzech własnych checkpointów SST-2 i siedmiu metod XAI z API oraz istniejącym eksploratorem. Nie wymaga oczekiwania na pozostałe wyniki GPU. SST-2 ma kompletny zweryfikowany import i analizę; PolEmo2, SNLI i CDSC-E nadal oczekują na kompletne wyniki i ich walidację/import. Częściowe kopie Colab CLI nie oznaczają zamknięcia tych eksperymentów. Po otrzymaniu wyników wracamy do kontroli archiwów, importu i porównania metod na zgodnych próbach; integracja UI nie zastępuje tego zadania.

## P6: pierwsza integracja własnych SST-2 i siedmiu metod w eksploratorze

Udostępniono trzy własne checkpointy SST-2 (42/43/44) i adaptery siedmiu metod XAI w istniejącym API/UI. Predykcja i wyjaśnienie zachowują etykiety, offsety oraz run_id; attention/random mają osobne legendy i kolory. Sprawdzono mały rzeczywisty Transformer, trzy zaimportowane modele i siedem metod przez lokalne API oraz IG/rollout w przeglądarce. Przegląd wykrył brak blokady tokenizatora podczas kontroli pokrycia i błędy obsługi niekompletnych checkpointów; oba przypadki odtworzono testami i poprawiono. [Zakres i uruchomienie](Etap3%20-%20integracja%20SST2%20w%20aplikacji.md). Pozostałe zbiory GPU nadal oczekują na komplet i import. P6 nie jest zamknięty: porównania metod, pozostałe modele i materiały spotkania wymagają dalszej pracy.

## P6: wszystkie własne modele Transformerów EN/PL w eksploratorze

Rozszerzono konfigurację o dziewięć checkpointów: SNLI, PolEmo2 i CDSC-E dla seedów 42/43/44. Łącznie eksplorator udostępnia 12 własnych Transformerów z siedmioma metodami XAI. Testy i kontrola rzeczywistych modeli potwierdzają klasy, run_id, polskie znaki i odrębne offsety P/H. W przeglądarce sprawdzono IG dla polskiego sentymentu i polskiego NLI. Etap 2 ma status done, etap 3 current. [Zakres i dowody](Etap3%20-%20integracja%20modeli%20EN%20PL.md). Integracja modeli jest niezależna od oczekujących wyników GPU PolEmo2/SNLI/CDSC-E; pełna ewaluacja, porównania metod oraz pozostałe warunki P6 pozostają otwarte.

## P6: rzeczywiste porównanie metod i comp/suff pojedynczego przykładu

Strona porównania zastępuje mocki rzeczywistym endpointem /api/compare: jeden model/run, oryginalne wejście, jawny wspólny target, parametry i pokrycie oraz oddzielny błąd każdej metody. Comp/suff wykorzystują pełne atrybucje, delete, signed i pięć k; cechy liniowe TF-IDF nie są traktowane jak wystąpienia słów. Interfejs odrzuca stary kontekst odpowiedzi i oznacza obcięte fragmenty. Zweryfikowano prawdziwe SST-2, CDSC-E i TF-IDF: 12 wyjaśnień oraz 55 punktów comp/suff. [Zakres, API i ograniczenia](Etap3%20-%20porownanie%20metod%20w%20aplikacji.md). Pełne wyniki GPU PolEmo2/SNLI/CDSC-E nadal są oczekujące; to porównanie pojedynczych przykładów, nie pełny dashboard wyników badań.

## SST-2: figury i interpretacja na wspólnej próbie 250

Przygotowano dziewięć figur PNG/PDF: comp/suff dla delete/mask z oddzielnymi seedami, sparowane kontrasty względem randomu przy ilustracyjnym k=20% i zarejestrowane czasy ukończonych wywołań. Wszystkie metody używają dokładnie tych samych 250 ID; nie mieszano szybkich prób 872 z wolnymi 250. Nowa analiza zawiera 39 warunków, 780 punktowych warunkowych CI i 30 kontrastów/600 CI, bez poolingu seedów. [Pliki, wnioski i ograniczenia](Etap3%20-%20wykresy%20i%20wnioski%20SST2.md). Zweryfikowano źródłowe publikacje i paczkę ZIP; obejrzano wszystkie figury. Regresja: 641 testów przechodzi, 8 CUDA pominiętych lokalnie. Pełne wyniki PolEmo2/SNLI/CDSC-E nadal oczekują na odebranie i import. Kolejny lokalny krok: wykres poprawności IG own/Captum.

## P4/RQ2: kontrola numeryczna IG own/Captum EN/PL

Wykonano kontrolę dokładnego modelu liniowego i funkcji czwartego stopnia oraz ośmiu lokalnych modeli: czterech BiLSTM i czterech własnych Transformerów (seed 42). Dla jednego przykładu na model porównano 8/16/32/64/128 kroków przy stałym target/PAD/logit/sum/midpoint. Maksymalna różnica słownych IG own/Captum nie przekracza 9,54e-7. Zupełność liczona jest z surowych IG. Dla HerBERT PolEmo2 błąd silnie oscyluje i pozostaje około 0,166 logitu przy 128 krokach - zgodność backendów nie oznacza dostatecznej dokładności całki. [Figury, dane i ograniczenia](Etap3%20-%20kontrola%20poprawnosci%20IG.md). Regresja: 644 przechodzi, 8 CUDA pominiętych. Pełne wyniki GPU PolEmo2/SNLI/CDSC-E nadal oczekują na import; nie zmieniano ich budżetów ani paczek.

## Fundament embeddingów pretrained

Dodano loader lokalnych GloVe EN i fastText EN/PL `.vec` oraz integrację z `train_bilstm`, zapis źródła/hashu i pokrycia typów słownika train, zamrażanie wag, round-trip i zgodność starszych checkpointów. Testy używają syntetycznych wektorów; właściwe wydania, runner wariantów, duże treningi i bi-encoder B pozostają do wykonania. [Szczegóły](Etap3%20-%20embeddingi%20pretrained.md). Nadal oczekujemy pełnych wyników XAI PolEmo2, SNLI i CDSC-E.

## Runner wariantów BiLSTM

Dodano osobne fazy plan/tune/train, jednakową siatkę 16 prób i wymiar 300, selekcję na val oraz końcowe seedy 42/43/44. Manifesty obejmują rzeczywiste pliki wektorów, a ukończone próby są wznawiane po kontroli hashy. Katalog wskazuje planowane GloVe 6B EN i fastText Common Crawl/Wikipedia EN/PL; rejestrator tworzy manifest po kontroli lokalnego pliku. Małe przebiegi CPU przeszły dla czterech zbiorów. Właściwe wektory, pokrycie, duże treningi i B nadal wymagają wykonania. [Instrukcja i ograniczenia](Etap3%20-%20runner%20wariantow%20BiLSTM.md). Nadal czekamy na komplet wyników XAI PolEmo2, SNLI i CDSC-E.

## Bi-encoder B

Wdrożono B dla SNLI i CDSC-E: osobne ścieżki P/H przez wspólny BiLSTM, reprezentację u, v, |u-v|, u*v, zapis architektury i zgodność starszych checkpointów A. Adapter gradientowy zachowuje oryginalną strukturę segmentów, a runner rozdziela tuning i checkpointy A/B. Małe treningi CPU, wznowienie i own/Captum IG sprawdzono na obu zadaniach. [Opis i ograniczenia](Etap3%20-%20bi-encoder%20B.md). Duże treningi, CUDA B i pomiar jakości pozostają otwarte; nadal czekamy na wyniki XAI PolEmo2, SNLI i CDSC-E.

## Rzeczywiste embeddingi i pilot CPU

Pobrano i zweryfikowano pełne GloVe 6B 300d oraz fastText EN/PL. Przygotowano zwarte słowniki wyłącznie z unii słowników train, zapisano hashe pełnych źródeł i pochodzenie filtracji, a pokrycie zmierzono osobno na train/val bez odczytu testu. Pilot obejmuje 15 rzeczywistych wariantów scratch/GloVe/fastText i A/B w izolowanych procesach CPU. Nie stanowi pełnych treningów ani pomiaru GPU. [Raport i ograniczenia](Etap3%20-%20rzeczywiste%20embeddingi%20i%20pilot%20BiLSTM.md). Kolejny krok to przenośny pakiet i pilot CUDA/VRAM. Nadal oczekujemy wyników XAI PolEmo2, SNLI i CDSC-E.

## Przenośny pakiet BiLSTM i pilot CUDA

Zbudowano zweryfikowany ZIP około 71 MB z kodem, podstawowymi danymi czterech zbiorów i trzema compactami wektorów, bez macOS-owych zależności ścieżek. Dodano automatyczny pilot 15 przypadków CUDA/VRAM, weryfikację wejść, eksport pełny/częściowy i notebook z jednym uruchomieniem całej serii. Na rozpakowanej kopii przeszły rzeczywiste diagnostyki CPU SNLI/B/fastText oraz CDSC-E/B/fastText i kontrola częściowego eksportu. CUDA pozostaje niewykonana; nie uruchamiano nowych sesji ani nie ingerowano w XAI PolEmo2. [Instrukcja i granice zakresu](Etap3%20-%20pakiet%20BiLSTM%20i%20pilot%20CUDA.md). Przed dużymi treningami nadal potrzebny jest odbiór VRAM oraz trwały backup/wznowienie poza VM. Nadal czekamy na wyniki XAI PolEmo2, SNLI i CDSC-E.

## Odbiór rzeczywistego pilota CUDA BiLSTM

Użytkownik przekazał pełny ZIP z T4 i podał około 5 minut całego uruchomienia. Zweryfikowano 15/15 przypadków oraz dokładne powiązanie z wejściowym pakietem, kodem i danymi. Maksymalny treningowy peak allocated wyniósł 616,67 MiB; zgodność prawdopodobieństw zwykłej predykcji i ścieżki XAI mieści się w 5,96e-8. [Wyniki i ograniczenia](Etap3%20-%20odbior%20pilota%20CUDA%20BiLSTM.md). Kolejny krok to trwały eksport i wznowienie treningów między VM, następnie pełne tuningi i replikacje. Wyniki XAI Transformerów PolEmo2, SNLI i CDSC-E nadal są oczekujące.

## Trwałe treningi BiLSTM między VM

Dodano przenośny format ścieżek storage_schema=2, przyrostowe archiwa ukończonych prób/replikacji, dwa indeksy metadanych oraz automatyczny restore i kontynuację kolejki. Kopie zapisują się poza projektem; błąd backupu zatrzymuje następny trening. Test trzech świeżych procesów i katalogów zakończył się postępem 1 → 2 → 9 bez zmiany pierwszego checkpointu. Przygotowano nowy ZIP około 71 MB i notebook 08 z domyślną pełną macierzą oraz zapisem na Google Drive. [Instrukcja i ograniczenia](Etap3%20-%20trwaly%20postep%20treningow%20BiLSTM.md). Rzeczywiste pełne treningi na Drive nadal wymagają wykonania; wcześniejszy pilot T4 pozostaje zgodny. Wyniki XAI PolEmo2, SNLI i CDSC-E nadal są oczekujące.

## Pełny odbiór BiLSTM i decyzja o IG dla B

Odebrano zweryfikowane 285 treningów: 240 prób tuningu oraz 45 końcowych modeli dla seedów 42/43/44, z 15 selekcjami val. Porównanie jakości embeddingów i A/B, z wartościami trzech seedów i ich SD, jest w [raporcie treningów](Etap3%20-%20porownanie%20treningow%20BiLSTM.md); dowód importu: results/bilstm_training_import_verification.json. API i pełna ewaluacja XAI pozostają osobnymi warunkami odbioru.

Weryfikacja protokołu IG obejmuje 540 przypadków PAD/UNK, odrębny pilot budżetu, pilot Gaussa i pełną macierz 90 przypadków B/PAD. Ten ostatni pomiar ma 48 sukcesów, 42 przekroczenia stabilności, 7 przekroczeń zupełności przy 256 i 2 przy 1024, bez timeoutów i błędów wykonania. [Analiza i decyzja](Etap3%20-%20analiza%20Gaussa%20B%20BiLSTM.md) zachowują wszystkie niepowodzenia. Dodatkowy, opisowy top5 jest zgodny jako zbiór w 89/90 przypadków i nie zmienia werdyktów.

Stała konfiguracja Gaussa 256/1024 nie zostaje globalnym protokołem ilościowego IG dla B. Produkcyjne ustawienia i wagi pozostały bez zmian, nie uruchomiono kolejnej serii ani ponownych treningów. Obowiązek kwalifikacji nowych wariantów w P4 nadal jest otwarty; pełnego zakresu nie zmniejszono. Wnioski oraz wykres seedów można wykorzystać w materiale RQ2 na spotkanie. Stan eksperymentów Transformerów jest odrębnym zakresem i nie został zamknięty tym odbiorem.

## Ograniczony pilot doprecyzowania IG

Wykonano pięć świeżych prób z drabiną 256/512/1024/2048/4096 i limitem 180 sekund na przypadek. Kontrola dodatnia i graniczny CDSC-E przeszły przy parze 512/1024; krótki SNLI nie spełnił stabilności nawet przy 4096, a dwa długie osiągnęły timeout podczas 2048. [Raport](Etap3%20-%20pilot%20doprecyzowania%20IG%20BiLSTM.md) zachowuje wszystkie niepowodzenia, ograniczenia referencji i celowy dobór próby. Zweryfikowano wznowienie bez przeliczenia pięciu przypadków oraz niezmienione hashe wcześniejszych 630 wyników. P4 pozostaje otwarty; nie uruchomiono kolejnej pełnej macierzy ani nie zmieniono progów lub ustawień produkcyjnych.

## Jawne niepowodzenia numeryczne IG

Dodano osobny kontrakt pięciu statusów i blokadę dostępu metryk do niezaliczonych atrybucji. Podsumowania zachowują pełny mianownik planu oraz oczekujące przypadki, a porównania sparowane korzystają z przecięcia zaliczonych ID. Odtworzenie na 95 zapisanych próbach zachowało 48/90 sukcesów stałego Gaussa i 2/5 doprecyzowania; wspólna zaliczona próba tych pięciu wejść ma jeden przypadek. [Kontrakt, dowody i dalszy odbiór](Etap3%20-%20statusy%20numeryczne%20IG.md). Nie uruchomiono modeli ani nie zmieniono historycznych werdyktów. Integracja nowego kontraktu z przyszłym runnerem B i kwalifikacja protokołu pozostają otwarte w P4.

## Runner diagnostyczny B z kontraktem statusów

Podłączono kontrakt do osobnej kolejki 90 przypadków B/PAD, z domyślnym limitem jednej nowej próby, timeoutem 180 sekund i kontrolą checkpointu, wejścia, targetu oraz zachowanych tokenów. Zaimportowano wszystkie pięć wyników doprecyzowania, także niepowodzenia. Nowy rzeczywisty przypadek SNLI B/fastText/42 przeszedł przy 1024 w 11,18 s na CPU. Stan odbioru: trzy zaliczone, jedno niepowodzenie numeryczne, dwa timeouty i 84 oczekujące. [Runner, komendy i ograniczenia](Etap3%20-%20runner%20diagnostyczny%20IG%20B.md). Regresja obejmuje 81 testów oraz niezmienność plików i indeksu przy wznowieniu bez nowych prób. Pełnego przebiegu ani metryk comp/suff nie wykonano; P4 pozostaje otwarty.

## Kontynuacja pełnej macierzy diagnostycznej B

Uruchomiono pozostałe 84 próby lokalnie na CPU, z zachowaniem dotychczasowych plików i parametrów. Pierwszy zweryfikowany snapshot kontynuacji ma 11/90 zapisanych prób: osiem zaliczonych, jedno niepowodzenie numeryczne, dwa timeouty i 79 oczekujących. Kolejka nadal pracowała podczas odczytu. Dodano audyt snapshotu bez blokowania workera; domyślny audyt końcowy wymaga wszystkich 90 prób i nie zamienia niepowodzeń w sukcesy. [Odczyt postępu i audyt](Etap3%20-%20runner%20diagnostyczny%20IG%20B.md#kontynuacja-pozostałych-przypadków-i-audyt). Bieżący raport zapisuje się w `results/bilstm_ig_diagnostics_analysis.json`; snapshoty mają jawne `complete=false`, dopóki pozostałe próby nie zostaną zakończone. Metryki słowne i kwalifikacja P4 nadal pozostają otwarte.

## Odbiór 90/90 diagnostycznych prób B

Pełna seria zakończona i zweryfikowana audytem końcowym: 81 zaliczonych, pięć niepowodzeń numerycznych, cztery timeouty i zero błędów wykonania. Nie ma oczekujących przypadków. Zachowano wszystkie pięć importów, a pełne wznowienie nie uruchomiło żadnego workera ani nie zmieniło 90 plików lub indeksu. [Wyniki, lokalizacja dziewięciu braków i ograniczenia](Etap3%20-%20runner%20diagnostyczny%20IG%20B.md#końcowy-odbiór-pełnej-macierzy). Raport `results/bilstm_ig_diagnostics_analysis.json` ma `complete=true`, dowód odbioru to `results/bilstm_ig_diagnostics_completion.json`. Ilościowy protokół nadal nie został przyjęty globalnie; metryki słowne i dalszy odbiór P4 pozostają otwarte.

## Projekcja IG B na słowa i comp/suff

Odebrano integrację zapisanych IG z widocznymi wystąpieniami słów i metrykami: 81 dostępnych przypadków, dziewięć jawnych braków, 810 wierszy delete/mask na siatce 1/5/10/20/50% i 162 warunki kontroli końców siatki. Zachowano segmenty, offsety, surową masę atrybucji, oryginalny target i checkpoint. [Zakres, pliki i weryfikacja](Etap3%20-%20IG%20B%20na%20slowach%20i%20comp%20suff.md). Wszystkie 81 projekcji odtworzono identycznie, wznowienie nie zmieniło wyników, a 83 testy przechodzą. To warunkowe metryki na celowej próbie val SNLI/CDSC-E, bez ponownego liczenia IG lub użycia testu. Porównania metod, pełny zakres eksperymentów i kwalifikacja P4 nadal pozostają otwarte.

## Porównanie metod na zgodnych wejściach B

Zamrożono 13 warunków na pełnych 90 wejściach val: importowane IG, random/101/102/103, occlusion delete/mask, gradient × input, LIME/101/102/103 i SHAP/101/102/103. Plan obejmuje 1170 rekordów metoda-wejście, bez filtrowania referencji przez niepowodzenia IG. Po odbiorze 90 importów i sześciu referencji uruchomiono pozostałą kolejkę lokalnie na CPU. [Zakres, metody i trwały zapis](Etap3%20-%20porownanie%20metod%20BiLSTM%20B.md). Kontrasty zachowują wspólne ID, checkpointy, klasy, offsety i osobne seedy; nie mają interpretacji populacyjnej. Regresja obejmuje 157 testów i wznowienie pierwszych 96 rekordów bez zmian. Pełny odbiór kolejki, dalszy zakres P4/P5 i badania testowe pozostają otwarte.

## Odbiór porównania metod B

Porównanie diagnostyczne zakończone: 1170/1170 rekordów, 1080 ukończonych wyjaśnień referencyjnych i dziewięć zachowanych braków IG, bez błędów wykonania. [Końcowy odbiór i opisowe przykłady EN/PL](Etap3%20-%20porownanie%20metod%20BiLSTM%20B.md#końcowy-odbiór-i-opisowa-ilustracja). Audyt sprawdził 11 610 wierszy metryk i odtworzył 1950 podsumowań warunków oraz 1800 kontrastów na wspólnych ID; sprawdził 1170 plików, 15 checkpointów i pełne wznowienie bez zmian. Dowód to `results/bilstm_method_comparison_completion.json`, raport `results/bilstm_method_comparison_analysis.json` ma `complete=true`. Wyniki opisują celową próbę val, z osobnymi modelami i seedami; pełna ewaluacja testowa i pozostały odbiór P4/P5 pozostają otwarte.

## Figury BiLSTM B do materiałów na spotkanie

Przygotowano 23 figury PNG/PDF, trzystronicowy pakiet główny i notatki w docelowym katalogu prezentacji. [Opis eksportów, testów i interpretacji](Etap3%20-%20figury%20i%20wnioski%20BiLSTM%20B.md). Referencje przeliczono na te same ID dostępne dla IG, z n=3-6/6 osobno dla każdego modelu; figury paired pokazują pojedyncze wejścia i średnie, bez CI populacyjnych lub uśredniania seedów. Przeszły 24 testy i kontrola wizualna trzech stron PDF oraz układów aneksu. Modele i eksperymenty źródłowe pozostały bez zmian. Notatki przedstawiają wyniki warunkowe na val; pełna prezentacja i dalszy odbiór P4/P5 pozostają otwarte.
