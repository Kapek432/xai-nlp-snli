# Etap 3 - postęp implementacji

Plan: [Spotkanie 3 - implementacja i materiały](Spotkanie3%20-%20plan%20implementacji%20i%20materialow.md). Zakres i kolejność pozostają zgodne z zaakceptowanym planem; bez harmonogramu kalendarzowego.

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

`neural/attribution.py` zawiera `AttributionBatch` i protokół `GradientModel`. BiLSTM udostępnia `encode_for_attribution`, `attribution_embeddings` oraz `attribution_logits`: oryginalne długości i maska poolingu pozostają stałe także dla PAD baseline'u, a separator, padding i syntetyczny UNK pustego wejścia nie podlegają interpolacji. Model pozostaje w eval, z wyłączonym dropout. CUDA ma osobną ścieżkę bez cuDNN podczas różniczkowalnego forward; test GPU oczekuje na urządzenie CUDA. Zachowano również dokładną alokację starego `legacy_v1`, włącznie z jego historycznymi przypadkami brzegowymi, zamiast zmieniać interpretację checkpointów.

Porównanie z kodem BiLSTM z commitu `e10d6c5` na zapisanych checkpointach SST-2, SNLI, PolEmo i CDSC-E dało zerową różnicę predykcji dla sprawdzonych przykładów. Raport: `results/bilstm_gradient_adapter_verification.json`. To kontrola na CPU, nie dowód zgodności wszystkich możliwych wejść ani weryfikacja GPU. Istniejące 9 testów frontendu, w tym offsetów po emoji, również przechodzi.

## Pierwszy odcinek P4: Integrated Gradients

`explain/ig.py` zastępuje szkielet działającymi implementacjami own i Captum korzystającymi z tego samego całkowania midpoint (`riemann_middle`). Obsługuje logit/probability, stałą klasę docelową, agregację sum/mean/max i widoczne słowa. Predykcja oryginalna jest zapisywana oddzielnie od wybranej klasy wyjaśnienia. Błąd zupełności liczony jest na surowych atrybucjach embeddingów przed agregacją i normalizacją, więc mean/max nie tworzą fałszywego wyniku kontroli. Captum przetwarza punkty ścieżki pojedynczo, zachowując zgodność masek; optymalizacja batchowania pozostaje dalszym zadaniem wydajnościowym.

Testy obejmują model liniowy o znanych atrybucjach, zbieżność na modelu nieliniowym, zgodność obu backendów, jawny target i target wybierany per przykład, zmianę zwycięskiej klasy wzdłuż ścieżki, surową zupełność przy mean/max, wywołanie wewnątrz `torch.no_grad()`, puste wejście i obcięcie BiLSTM. Przeprowadzono niezależny przegląd P1 i IG bez ustaleń wymagających poprawki. Dodatkowa kontrola na docelowym GPU pozostaje do wykonania.

Końcowa regresja tego odcinka: `uv run pytest -q` - 169 przechodzących testów i 1 pominięty test CUDA. Lint wszystkich zmienionych modułów i testów oraz `git diff --check` bez błędów; `npm --prefix web test` - 9 przechodzących testów.

Powtarzalna kontrola rzeczywistych checkpointów:

```bash
uv run python scripts/verify_ig.py
```

Skrypt korzysta z przykładów i kroków diagnostycznych z configu, utrwala checkpointy/źródła przez manifest `ExperimentRun` i publikuje `results/ig_verification.json`, `results/ig_verification_run.json` oraz `results/figures/ig_completeness.png`. Obejmuje po jednym przykładzie konfiguracyjnym dla czterech modeli na CPU i kroki 8/16/32/64. W wykonanym przebiegu maksymalna różnica atrybucji own/Captum była mniejsza niż 1e-6. Błąd zupełności przy 64 krokach był mniejszy niż przy 8 dla każdego przykładu, lecz nie malał ściśle w każdym kroku SST-2. Są to kontrole numeryczne, nie wyniki wierności ani porównanie jakości metod na próbce testowej.

Decyzja wykonawcza: wykonujemy pionowy test P1 -> IG na istniejącym BiLSTM przed dokończeniem macierzy P0, ponieważ pozwala wykryć błędy wspólnego adaptera przed treningami transformerów. Nie zamraża to hiperparametrów eksperymentów ani siatki ablacji na podstawie pokazanych przykładów. Przygotowanie API, odblokowanie funkcji w UI, pozostałe metody i comp/suff pozostają osobnymi pakietami.

## Następne pakiety

Przygotowano [notebook i paczkę Colab Etapu 3](Etap3%20-%20Colab%20GPU.md). Runner obsługuje jawne CUDA i porównanie z CPU, a wynik trafia do osobnego `results/gpu_checks/`. Eksporter wymaga wykonanego testu CUDA bez skipa i zgodnych manifestów/hashy pełnego przebiegu. Lokalnie sprawdzono kod i ścieżkę CPU; faktyczne wykonanie GPU w Colabie oraz weryfikacja pobranego archiwum pozostają oczekujące.

Kontrola pakietu Colab: 188 testów przechodzi, 1 test CUDA jest lokalnie pominięty; lint i `git diff --check` bez błędów. Notebook ma poprawny schemat i kompilujące się komórki Python. Runner CPU przeszedł kontrolę czterech checkpointów z krokiem diagnostycznym 2 w osobnym katalogu tymczasowym. Walidator eksportu sprawdził również 113 plików historii tego rzeczywistego przebiegu CPU. Przegląd wskazał konflikt z obcym pakietem `tests` i brak kontroli kopii źródeł w eksporcie; oba przypadki odtworzono testami, a następnie poprawiono. Pozostaje rzeczywiste uruchomienie na GPU.

- [ ] Dokończyć P0: macierz modeli/wariantów i rejestr runów, konfiguracja seedów oraz siatka ablacji zamrażana na walidacji.
- [ ] P1: infrastruktura i adapter BiLSTM są wdrożone; pozostają kontrole rzeczywistych tokenizerów transformerów w P2 i GPU CUDA.
- [ ] P2: wrapper i treningi DistilBERT/HerBERT.
- [ ] P3: embeddingi pretrained i bi-encoder B.
- [ ] P4: IG own/Captum i pierwsze testy RQ2 są wdrożone dla BiLSTM; pozostają pozostałe metody i integracja nowych modeli.
- [ ] P5: runner, comp/suff i bootstrap.
- [ ] P6: prawdziwe porównania w aplikacji, potem materiały spotkania 3.
