# Spotkanie 2 — mapa zagadnień do kodu

Mapa uzupełnia [report/prezentacje/spotkanie2/Spotaknie2-FINAL-PLAN.md](/Users/klipiec/Desktop/xai-nlp-snli/report/prezentacje/spotkanie2/Spotaknie2-FINAL-PLAN.md) i odpowiada zagadnieniom z 54 slajdów. Stan sprawdzony w kodzie 26 października 2026 r. Linki prowadzą do lokalnych plików i konkretnych linii; po zmianach kodu numery linii mogą się przesunąć. Nazwy funkcji i klas pozwalają ponownie odnaleźć wskazany fragment.

## Jak czytać statusy

- **Implementacja:** w kodzie jest właściwa logika danego elementu. Nie oznacza to ponownego uruchomienia treningu lub eksperymentu podczas przygotowania tej mapy.
- **Prototyp:** kod eksperymentalny w notebooku, poza wspólną implementacją i API.
- **Szkielet:** istnieje funkcja i jej interfejs, ale wykonanie kończy się `NotImplementedError`.
- **Plan / konfiguracja:** element opisano w konfiguracji lub dokumentacji, ale nie ma jeszcze właściwej implementacji.
- **Makieta UI:** widok korzysta z przykładowych danych, a nie wyników danego eksperymentu.

## 1. Zadania, języki i zbiory danych

### Klasyfikacja sentymentu, NLI oraz rozdzielenie EN/PL

- **Implementacja:** [common/tasks.py:11](/Users/klipiec/Desktop/xai-nlp-snli/common/tasks.py:11) — `DatasetSpec`, `DATASETS` i `get_dataset()` określają identyfikator zbioru, język, typ zadania, klasy i źródło. To wspólny katalog SST-2, SNLI, PolEmo2.0-IN i CDSC-E.
- **Format wejścia:** [common/interface.py:12](/Users/klipiec/Desktop/xai-nlp-snli/common/interface.py:12) — `TextBatch` dopuszcza listę tekstów albo listę par `(premise, hypothesis)`; `PredictProbaModel` określa wspólny interfejs predykcji.
- **Rozróżnienie zadania i sposobu kodowania:** [neural/bilstm.py:24](/Users/klipiec/Desktop/xai-nlp-snli/neural/bilstm.py:24) oraz [baselines/tfidf_lr.py:113](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py:113) — sentyment korzysta z tekstu, a NLI z pary lub, w kontrolnym baseline, samej hipotezy.

### SST-2

- **Implementacja:** [data_io/sst2.py:21](/Users/klipiec/Desktop/xai-nlp-snli/data_io/sst2.py:21) — pobranie `nyu-mll/glue`, konfiguracja `sst2`, mapowanie kolumn do `text` i `label`.
- **Train/val/test:** ta sama funkcja grupuje identyczne teksty przed podziałem, stratyfikuje grupy i zachowuje oryginalne etykiety. Oficjalny GLUE validation staje się lokalnym testem, ponieważ oficjalny test nie udostępnia etykiet.
- **Zapis danych i liczebności:** [data_io/sst2.py:102](/Users/klipiec/Desktop/xai-nlp-snli/data_io/sst2.py:102) — pliki Parquet oraz `summary.json` z rozmiarem podziałów i rozkładami klas.
- **Uruchomienie przygotowania EN:** [scripts/prepare_data.py:22](/Users/klipiec/Desktop/xai-nlp-snli/scripts/prepare_data.py:22); ustawienia w [configs/config.yaml:17](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:17).
- **Kontrola w testach:** [tests/test_data_splits.py:9](/Users/klipiec/Desktop/xai-nlp-snli/tests/test_data_splits.py:9).

### SNLI

- **Implementacja:** [data_io/snli.py:66](/Users/klipiec/Desktop/xai-nlp-snli/data_io/snli.py:66) — pobranie `stanfordnlp/snli`, usunięcie przykładów bez etykiety (`-1`), wybór stratyfikowanego podzbioru treningowego i próby `test_explain`.
- **Klasy:** [data_io/snli.py:18](/Users/klipiec/Desktop/xai-nlp-snli/data_io/snli.py:18) — entailment, neutral, contradiction; odpowiedni wspólny schemat znajduje się też w `common/tasks.py`.
- **Próba 50 000 par i 1000 przykładów XAI:** [configs/config.yaml:21](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:21) oraz przekazanie parametrów w [scripts/prepare_data.py:38](/Users/klipiec/Desktop/xai-nlp-snli/scripts/prepare_data.py:38). W loaderze nie ma osobnego utworzenia próby 250 dla wolnych metod SNLI; samo pole `shap_subset_size` w konfiguracji nie oznacza jej przygotowania.
- **Kontrola rozłączności przy treningu:** [scripts/train_baselines.py:41](/Users/klipiec/Desktop/xai-nlp-snli/scripts/train_baselines.py:41) i [scripts/train_bilstm.py:34](/Users/klipiec/Desktop/xai-nlp-snli/scripts/train_bilstm.py:34). Loader SNLI sam nie wywołuje wspólnego walidatora rozłączności.

### PolEmo2.0-IN

- **Implementacja:** [data_io/polemo2.py:21](/Users/klipiec/Desktop/xai-nlp-snli/data_io/polemo2.py:21) — pobranie źródła przy zadanej rewizji, zachowanie oficjalnych podziałów oraz identyfikatorów przykładów.
- **Cztery klasy:** [data_io/polemo2.py:13](/Users/klipiec/Desktop/xai-nlp-snli/data_io/polemo2.py:13) — mapowanie etykiet źródłowych na negative, positive, neutral i ambiguous przez schemat `DatasetSpec`.
- **Wspólna walidacja i przygotowanie prób PL:** [data_io/polish.py:120](/Users/klipiec/Desktop/xai-nlp-snli/data_io/polish.py:120).
- **Uruchomienie przygotowania PL:** [scripts/prepare_polish_data.py:19](/Users/klipiec/Desktop/xai-nlp-snli/scripts/prepare_polish_data.py:19).
- **Kontrola w testach:** [tests/test_polish_data.py:47](/Users/klipiec/Desktop/xai-nlp-snli/tests/test_polish_data.py:47).

### CDSC-E i kierunek B → A

- **Implementacja:** [data_io/cdsc_e.py:16](/Users/klipiec/Desktop/xai-nlp-snli/data_io/cdsc_e.py:16) — wymaga jawnego `premise_column`; wskazana kolumna staje się przesłanką, druga hipotezą.
- **B jako P, A jako H:** przekazujemy `premise_column="sentence_B"`. Adapter nie zakłada tego automatycznie, aby kierunek był świadomą decyzją po audycie.
- **Klasy i identyfikatory:** [data_io/cdsc_e.py:13](/Users/klipiec/Desktop/xai-nlp-snli/data_io/cdsc_e.py:13) oraz budowa `example_id`, `source_pair_id`, `premise`, `hypothesis`, `label` w loaderze.
- **Uzasadnienie wyboru kierunku:** [docs/CDSC-E - audyt kierunku.md](</Users/klipiec/Desktop/xai-nlp-snli/docs/CDSC-E - audyt kierunku.md>) — dokumentacja źródłowa decyzji; nie jest algorytmem wyznaczającym kierunek.
- **Kontrola w testach:** [tests/test_polish_data.py:122](/Users/klipiec/Desktop/xai-nlp-snli/tests/test_polish_data.py:122) i [tests/test_prepare_polish_data.py:27](/Users/klipiec/Desktop/xai-nlp-snli/tests/test_prepare_polish_data.py:27).

### e-SNLI i ludzkie zaznaczenia

- **Implementacja częściowa:** [data_io/snli.py:25](/Users/klipiec/Desktop/xai-nlp-snli/data_io/snli.py:25) — inspekcja przykładowych danych `niurl/eraser_esnli` i sprawdzenie obecności `premise_evidence_span` oraz `hypothesis_evidence_span`.
- **Zapis raportu dostępności:** [data_io/snli.py:169](/Users/klipiec/Desktop/xai-nlp-snli/data_io/snli.py:169). To kontrola zasobu, a nie pełne dopasowanie zaznaczeń do wszystkich przykładów i ocena zgodności XAI.
- **Makieta przyszłej oceny:** [web/src/pages/EsnliPage.tsx:32](/Users/klipiec/Desktop/xai-nlp-snli/web/src/pages/EsnliPage.tsx:32) — stałe przykładowe zaznaczenia i dane z `mocks/stages.ts`; brak gotowego eksperymentu precision/recall/F1/IoU względem e-SNLI.

### Podziały, przecieki danych i powtarzalne próby

- **Brak identycznych wejść między train/val/test:** [data_io/validation.py:8](/Users/klipiec/Desktop/xai-nlp-snli/data_io/validation.py:8) — porównanie tekstów lub par P/H; pochodne próby wyjaśnień mogą należeć do testu.
- **Walidacja danych PL:** [data_io/polish.py:20](/Users/klipiec/Desktop/xai-nlp-snli/data_io/polish.py:20), `text_column()` i `label_column()` — wymaganie pełnego SHA rewizji, poprawnych tekstów i znanych etykiet.
- **Zagnieżdżone próby PL:** [data_io/polish.py:86](/Users/klipiec/Desktop/xai-nlp-snli/data_io/polish.py:86) i [data_io/polish.py:120](/Users/klipiec/Desktop/xai-nlp-snli/data_io/polish.py:120) — próbkowanie proporcjonalne z zachowaniem klas; `test_explain_slow` powstaje z `test_explain`.
- **Pełny test przy zbyt dużym żądaniu próby:** `_sample()` zwraca cały zbiór, jeśli żądany rozmiar jest nie mniejszy od liczby przykładów. Stąd np. 1000 w konfiguracji może oznaczać pełne 722 przykłady PolEmo.
- **Integralność zapisanych danych PL:** [data_io/prepared.py:13](/Users/klipiec/Desktop/xai-nlp-snli/data_io/prepared.py:13) — SHA-256 plików, zgodność metadanych i klas oraz ponowna kontrola rozłączności.
- **Ważne ograniczenie:** porównanie identycznych wejść nie wykrywa wszystkich semantycznych podobieństw, wspólnego pochodzenia fraz ani współdzielonych pojedynczych zdań w różnych parach NLI.

## 2. Modele i uczenie

### TF-IDF, unigramy/bigramy i regresja logistyczna

- **Implementacja modelu:** [baselines/tfidf_lr.py:64](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py:64).
- **Konstrukcja potoku:** [baselines/tfidf_lr.py:393](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py:393) — `TfidfVectorizer`, parametry `ngram_range`, `max_features`, `min_df` i `LogisticRegression` z parametrem `C`.
- **NLI jako para:** w `_build_pipeline()` `FeatureUnion` tworzy oddzielne wektory TF-IDF przesłanki i hipotezy. To inna reprezentacja niż jedna sekwencja z separatorem w BiLSTM.
- **Uczenie i predykcja:** [baselines/tfidf_lr.py:117](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py:117), `predict_proba()` i `predict()`.
- **Uczenie EN:** [scripts/train_baselines.py:114](/Users/klipiec/Desktop/xai-nlp-snli/scripts/train_baselines.py:114) wywołuje [baselines/tfidf_lr.py:491](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py:491), `train_snli()` i `train_hypothesis_only()`.
- **Uczenie PL:** [baselines/polish_training.py:18](/Users/klipiec/Desktop/xai-nlp-snli/baselines/polish_training.py:18); skrypt wejściowy [scripts/train_polish_baselines.py:18](/Users/klipiec/Desktop/xai-nlp-snli/scripts/train_polish_baselines.py:18).
- **Strojenie EN:** [scripts/tune_baselines.py:66](/Users/klipiec/Desktop/xai-nlp-snli/scripts/tune_baselines.py:66) i `_run()` — siatka parametrów, wybór przez wynik walidacyjny; ustawienia w [configs/config.yaml:28](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:28).

### Baseline tylko hipotezy i model większościowy

- **Tylko hipoteza — EN:** [baselines/tfidf_lr.py:546](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py:546) oraz [baselines/tfidf_lr.py:466](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py:466) — wybór H zamiast pary P/H.
- **Tylko hipoteza — PL:** [baselines/polish_training.py:42](/Users/klipiec/Desktop/xai-nlp-snli/baselines/polish_training.py:42) — uczenie wariantów `pair` i `hypothesis` na tym samym zbiorze.
- **Większościowy — EN:** [scripts/analyze_english.py:76](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py:76) — klasa wybierana z rozkładu train i stałe predykcje dla poszczególnych podziałów.
- **Większościowy — PL:** [baselines/polish_training.py:55](/Users/klipiec/Desktop/xai-nlp-snli/baselines/polish_training.py:55) — analogiczny punkt odniesienia zapisany z metrykami baseline.
- **Ograniczenie interpretacji:** porównanie osobno trenowanych modeli pary i H nie jest testem podmiany przesłanki w jednym modelu.

### BiLSTM: architektura i embeddingi uczone od zera

- **Implementacja:** [neural/bilstm.py:64](/Users/klipiec/Desktop/xai-nlp-snli/neural/bilstm.py:64) — `nn.Embedding`, dwukierunkowy `nn.LSTM`, dropout i warstwa `nn.Linear`.
- **Przejście w przód:** [neural/bilstm.py:104](/Users/klipiec/Desktop/xai-nlp-snli/neural/bilstm.py:104) — embeddingi → pakowanie sekwencji → BiLSTM → średnia stanów z pominięciem PAD → logity klas.
- **Prawdopodobieństwa:** [neural/bilstm.py:177](/Users/klipiec/Desktop/xai-nlp-snli/neural/bilstm.py:177) — wrapper `BiLSTMPredictProba`, `softmax` i wyłączenie gradientów podczas zwykłej predykcji. Ten wrapper nie jest jeszcze backendem gradientowym IG.
- **Zapis i wczytanie modelu:** [neural/bilstm.py:237](/Users/klipiec/Desktop/xai-nlp-snli/neural/bilstm.py:237) i `load()` — wagi, słownik, konfiguracja, wersja kodowania, historia i metadane.
- **Kontrola w testach:** [tests/test_bilstm.py:117](/Users/klipiec/Desktop/xai-nlp-snli/tests/test_bilstm.py:117) oraz [tests/test_polish_bilstm.py:41](/Users/klipiec/Desktop/xai-nlp-snli/tests/test_polish_bilstm.py:41).

### Tokenizacja, słownik, padding i separator P/H

- **Tokenizacja słowna:** [neural/tokenizer.py:11](/Users/klipiec/Desktop/xai-nlp-snli/neural/tokenizer.py:11) — podział tekstu na tokeny używane przez BiLSTM.
- **Słownik i tokeny specjalne:** [neural/vocab.py:11](/Users/klipiec/Desktop/xai-nlp-snli/neural/vocab.py:11) — `build()`, `encode()`, `pad_id`, `unk_id`, `sep_id`; słownik powstaje z train przez [neural/training.py:127](/Users/klipiec/Desktop/xai-nlp-snli/neural/training.py:127).
- **Kodowanie pary:** [neural/encoding.py:7](/Users/klipiec/Desktop/xai-nlp-snli/neural/encoding.py:7) — jedna sekwencja P + `<sep>` + H; warianty `balanced_v2` oraz kompatybilny ze starszymi checkpointami `legacy_v1`.
- **Zgodność treningu i predykcji:** [neural/training.py:57](/Users/klipiec/Desktop/xai-nlp-snli/neural/training.py:57) oraz [neural/bilstm.py:207](/Users/klipiec/Desktop/xai-nlp-snli/neural/bilstm.py:207) korzystają ze wspólnego kodowania pary.
- **Padding batcha:** [neural/training.py:103](/Users/klipiec/Desktop/xai-nlp-snli/neural/training.py:103); w modelu padding pomija się przy uśrednianiu stanów.
- **Kontrola w testach:** [tests/test_bilstm.py:72](/Users/klipiec/Desktop/xai-nlp-snli/tests/test_bilstm.py:72) i [tests/test_polish_bilstm.py:70](/Users/klipiec/Desktop/xai-nlp-snli/tests/test_polish_bilstm.py:70).

### Trening, backpropagation, Adam, walidacja i early stopping

- **Implementacja pętli:** [neural/training.py:201](/Users/klipiec/Desktop/xai-nlp-snli/neural/training.py:201) — budowa słownika i loaderów, `CrossEntropyLoss`, `Adam`, `loss.backward()` oraz `optimizer.step()`.
- **Wybór checkpointu:** ta sama funkcja zapisuje najlepszy stan według `selection_metric` na val i zatrzymuje uczenie po `patience` epokach bez poprawy.
- **Kryterium:** dopuszczone są `accuracy` i `f1_macro`; konfiguracja PL wybiera macro-F1. Nie wybieramy checkpointu na teście.
- **Uruchomienie EN:** [scripts/train_bilstm.py:105](/Users/klipiec/Desktop/xai-nlp-snli/scripts/train_bilstm.py:105); **PL:** [neural/polish_training.py:50](/Users/klipiec/Desktop/xai-nlp-snli/neural/polish_training.py:50) przez [scripts/train_polish_bilstm.py:20](/Users/klipiec/Desktop/xai-nlp-snli/scripts/train_polish_bilstm.py:20).
- **Strojenie EN:** [scripts/tune_bilstm.py:67](/Users/klipiec/Desktop/xai-nlp-snli/scripts/tune_bilstm.py:67), `_tune_task()` i `_run()` — siatka parametrów oraz walidacja. Domyślne ustawienia i limity w [configs/config.yaml:84](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:84).
- **Przeuczenie:** nie jest osobnym modelem ani algorytmem. Ocenę opieramy na historii i różnicach train/val/test zapisanych przez powyższy kod i pokazanych na wykresach.

### Obcinanie tekstu i pokrycie wejścia

- **Pojedynczy tekst:** [neural/vocab.py:72](/Users/klipiec/Desktop/xai-nlp-snli/neural/vocab.py:72) — zastosowanie `max_len`.
- **Para NLI:** [neural/encoding.py:7](/Users/klipiec/Desktop/xai-nlp-snli/neural/encoding.py:7) — rozdzielenie budżetu między P/H i zachowanie miejsca na separator.
- **Informacja przy predykcji:** [neural/bilstm.py:154](/Users/klipiec/Desktop/xai-nlp-snli/neural/bilstm.py:154); API przekazuje `total_tokens`, `retained_tokens`, `truncated` w [api/main.py:242](/Users/klipiec/Desktop/xai-nlp-snli/api/main.py:242).
- **Raport PL:** [neural/polish_training.py:21](/Users/klipiec/Desktop/xai-nlp-snli/neural/polish_training.py:21) i jego użycie w `train_polish_bilstm()` — liczba obciętych przykładów, odsetek i kwantyle długości.
- **Raport EN:** [scripts/analyze_english.py:116](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py:116) — kontrola pokrycia wejść istniejących checkpointów.

### DistilBERT, HerBERT, GloVe, fastText, bi-encoder i awaryjny CNN

- **DistilBERT — prototyp:** [notebooks/00_prototype.ipynb](/Users/klipiec/Desktop/xai-nlp-snli/notebooks/00_prototype.ipynb) — komórka 3 wczytuje gotowy `AutoModelForSequenceClassification`, komórka 4 definiuje `predict_proba()`. Jest to gotowy model SST-2, a nie wspólny trening wszystkich zadań EN.
- **DistilBERT / HerBERT — plan integracji:** [configs/config.yaml:178](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:178) i sekcja `app.models` opisują przyszłe modele. W [api/registry.py:35](/Users/klipiec/Desktop/xai-nlp-snli/api/registry.py:35) są obecnie loadery tylko `tfidf` i `bilstm`; konfiguracja modelu nie oznacza implementacji jego treningu lub obsługi API.
- **GloVe / fastText — plan:** [configs/config.yaml:193](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:193); obecny `BiLSTMClassifier` tworzy embeddingi od zera, bez wczytywania tych wektorów.
- **Bi-encoder — plan:** [configs/config.yaml:198](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:198). Właściwy obecny encoder NLI znajduje się w `encode_pair()` i używa jednej sekwencji; nie ma jeszcze osobnego wariantu B.
- **CNN — wariant awaryjny w planie:** [docs/Plan realizacji.md:69](</Users/klipiec/Desktop/xai-nlp-snli/docs/Plan realizacji.md:69>); brak implementacji klasyfikatora CNN w obecnych modułach modeli.

## 3. Wyjaśnienia i analiza ważności

### Wspólny format atrybucji i przypisanie do P/H

- **Implementacja:** [common/interface.py:16](/Users/klipiec/Desktop/xai-nlp-snli/common/interface.py:16) i `Explanation` — słowo lub cecha, ważność, segment, typ `token`/`feature`, opcjonalne pozycje znakowe i metadane.
- **Agregacja podsłów:** [common/words.py:39](/Users/klipiec/Desktop/xai-nlp-snli/common/words.py:39) — `sum`, `mean` oraz `max` wybierające wartość o największym module; pomijanie tokenów specjalnych, segmenty i offsety.
- **Ograniczenie obecnej agregacji:** rozpoznaje kontynuacje WordPiece po `##`. Nie jest jeszcze pełnym rozwiązaniem agregacji BPE HerBERT przez identyfikatory słów/offsety tokenizatora.
- **Kontrola w testach:** [tests/test_words.py](/Users/klipiec/Desktop/xai-nlp-snli/tests/test_words.py) — agregacje, znaki, segmenty, tokeny specjalne i rozróżnienie pozycji powtórzonych słów.

### Dokładne lokalne wyjaśnienie regresji logistycznej: w × TF-IDF

- **Implementacja:** [baselines/tfidf_lr.py:194](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py:194) — transformacja konkretnego wejścia, wybór klasy, mnożenie współczynników przez wartości cech i sortowanie według modułu wkładu.
- **Znaki dla dwóch klas:** ta sama metoda odwraca znak współczynnika dla klasy negatywnej w binarnej LR. Dla par rozpoznaje segment po prefiksie `premise__` / `hypothesis__`.
- **Granularność:** są to wkłady cech, również bigramów (`kind="feature"`), a nie niezależne atrybucje każdego wystąpienia słowa. Opisują addytywny wynik klasy, nie addytywny rozkład prawdopodobieństwa.
- **API:** [api/main.py:54](/Users/klipiec/Desktop/xai-nlp-snli/api/main.py:54) i `EXPLAINERS` — jedyna obecnie zarejestrowana właściwa metoda wyjaśniania w API.
- **Kontrola w testach:** [tests/test_tfidf_baseline.py:8](/Users/klipiec/Desktop/xai-nlp-snli/tests/test_tfidf_baseline.py:8) i [tests/test_polish_baselines.py:27](/Users/klipiec/Desktop/xai-nlp-snli/tests/test_polish_baselines.py:27). To nie jest jeszcze pełny test zgodności IG/LIME/SHAP z algebrą LR.

### Globalne współczynniki per klasa i udział P/H w top-50

- **Implementacja:** [baselines/tfidf_lr.py:281](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py:281), `top_coefficients()` i `signed_top_coefficients()` — współczynniki modelu dla klasy, niezależne od pojedynczego wejścia.
- **Analiza klasowa:** [scripts/analyze_baseline_features.py:65](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_baseline_features.py:65) — cechy wspierające/przeciwne, największe moduły i podział na segmenty.
- **Udział segmentów:** [scripts/analyze_baseline_features.py:39](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_baseline_features.py:39) — sumowanie modułów **współczynników**, w top-50 lub w całym zbiorze cech. To nie jest `M_H` z lokalnych wyjaśnień.
- **Wykresy:** `_plot_signed_bars()` i `_plot_segment_share()` w tym samym skrypcie; zbiorcze wykresy per klasa przez [scripts/analyze_polish.py:82](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py:82). Kod jest używany także przez analizę EN.

### Integrated Gradients i Captum

- **Szkielet wspólnej metody:** [explain/ig.py:15](/Users/klipiec/Desktop/xai-nlp-snli/explain/ig.py:15) — parametry `backend="own"/"captum"`, `n_steps`, `target`; ciało zgłasza `NotImplementedError`.
- **Prototyp z właściwą logiką:** [notebooks/00_prototype.ipynb](/Users/klipiec/Desktop/xai-nlp-snli/notebooks/00_prototype.ipynb) — komórka 6, `forward_from_ids()` i `explain_ig_captum()`. `LayerIntegratedGradients` wyjaśnia logit przewidzianej klasy na warstwie embeddingów DistilBERT.
- **Baseline [PAD] w prototypie:** ta sama komórka zachowuje skrajne tokeny specjalne, podmienia tokeny treści na PAD i sumuje atrybucje po wymiarze embeddingu. Wywołanie zwraca też deltę zbieżności, ale prototyp nie tworzy pełnego raportu testów zupełności.
- **Konfiguracja:** [configs/config.yaml:121](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:121) — backend, liczba kroków i baseline. Wspólny szkielet nie realizuje jeszcze tej konfiguracji.
- **Braki względem pełnego protokołu:** własne IG, porównanie z Captum, obsługa BiLSTM i NLI/PL oraz pełne testy poprawności i ablacje.

### LIME

- **Szkielet wspólnej metody:** [explain/lime_expl.py:12](/Users/klipiec/Desktop/xai-nlp-snli/explain/lime_expl.py:12) — `num_samples`, interfejs modelu i `NotImplementedError`.
- **Prototyp:** [notebooks/00_prototype.ipynb](/Users/klipiec/Desktop/xai-nlp-snli/notebooks/00_prototype.ipynb) — komórka 8, `LimeTextExplainer` i `explain_lime()` wywołujące `explain_instance()` dla angielskiego zdania oraz funkcji predykcji gotowego DistilBERT.
- **Zakres:** prototyp nie jest jeszcze wspólną implementacją LIME dla par P/H, polskich zbiorów i wszystkich modeli ani backendem API.

### SHAP, attention rollout i proste punkty odniesienia

- **SHAP — szkielet:** [explain/shap_expl.py:12](/Users/klipiec/Desktop/xai-nlp-snli/explain/shap_expl.py:12); `max_evals` jest parametrem interfejsu, ale masker i algorytm SHAP nie są zaimplementowane. Wariant Partition jest decyzją metodologiczną.
- **Attention rollout — szkielet:** [explain/attention.py:12](/Users/klipiec/Desktop/xai-nlp-snli/explain/attention.py:12); brak logiki pobierania i łączenia macierzy attention. BiLSTM projektu nie ma modułu attention.
- **Occlusion — szkielet:** [explain/occlusion.py:15](/Users/klipiec/Desktop/xai-nlp-snli/explain/occlusion.py:15); deklaruje `delete`, `mask`, `pad`, ale nie wykonuje perturbacji.
- **Gradient × input — szkielet:** [explain/grad_x_input.py:12](/Users/klipiec/Desktop/xai-nlp-snli/explain/grad_x_input.py:12).
- **Random — szkielet:** [explain/random_baseline.py:12](/Users/klipiec/Desktop/xai-nlp-snli/explain/random_baseline.py:12); parametr `seed` nie oznacza, że losowanie ważności jest już wykonane.
- **Powiązanie metod z rodzinami modeli:** [configs/config.yaml:289](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:289) i [api/main.py:220](/Users/klipiec/Desktop/xai-nlp-snli/api/main.py:220) — katalog i sprawdzanie dopuszczalności; właściwe wykonanie wymaga backendu metody.

## 4. Metryki, wierność i artefakty NLI

### Accuracy, macro-F1, weighted-F1, precision/recall i macierze pomyłek

- **TF-IDF — implementacja:** [baselines/tfidf_lr.py:175](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py:175) — `accuracy_score`, `f1_score(..., average="macro")` oraz `average="weighted"`.
- **BiLSTM — implementacja:** [neural/training.py:149](/Users/klipiec/Desktop/xai-nlp-snli/neural/training.py:149) — ocena bez uczenia, te same rodziny metryk, jawny komplet klas.
- **Precision/recall/F1 per klasa i liczby pomyłek PL:** [baselines/polish_training.py:107](/Users/klipiec/Desktop/xai-nlp-snli/baselines/polish_training.py:107) oraz [neural/polish_training.py:146](/Users/klipiec/Desktop/xai-nlp-snli/neural/polish_training.py:146) — raporty klasyfikacji i macierze; stąd pochodzą np. recall entailment i F1 ambiguous.
- **Micro-F1:** wyjaśnione pojęciowo w planie mówienia. Kod raportuje accuracy, macro-F1 i weighted-F1; nie ma osobnej kolumny micro-F1. W klasyfikacji jednej etykiety przy uwzględnieniu wszystkich klas micro-F1 pokrywa się z accuracy.

### ERASER: comprehensiveness, sufficiency, delete i mask

- **Szkielety:** [eval/faithfulness.py:15](/Users/klipiec/Desktop/xai-nlp-snli/eval/faithfulness.py:15) i [eval/faithfulness.py:43](/Users/klipiec/Desktop/xai-nlp-snli/eval/faithfulness.py:43) — interfejsy przyjmują wyjaśnienia, procenty k i strategię `delete` / `mask`, ale obie funkcje zgłaszają `NotImplementedError`.
- **Konfiguracja:** [configs/config.yaml:131](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:131) — `k_percents`, strategia usuwania oraz ustawienia bootstrapu. Nie ma jeszcze pełnego kodu krzywych wierności i przedziałów ufności.
- **Makieta:** [web/src/pages/FaithfulnessPage.tsx:27](/Users/klipiec/Desktop/xai-nlp-snli/web/src/pages/FaithfulnessPage.tsx:27) używa `FAITHFULNESS_CURVES` i `METHOD_TIMES` z [web/src/mocks/stages.ts](/Users/klipiec/Desktop/xai-nlp-snli/web/src/mocks/stages.ts). To nie są wyniki obliczone przez funkcje `eval`.
- **Pułapki perturbacji i porównanie lokalne/globalne:** uzasadnienie metodologiczne, a nie osobne algorytmy. Ich miejsce w protokole opisują [report/sections/stan_wiedzy.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/sections/stan_wiedzy.tex) i [report/sections/metodologia.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/sections/metodologia.tex).

### M_H, średnie ważności segmentów i podmiana przesłanki

- **M_H — szkielet:** [eval/artifacts.py:12](/Users/klipiec/Desktop/xai-nlp-snli/eval/artifacts.py:12) — docstring definiuje udział sumy modułów ważności hipotezy w całkowitej masie ważności; ciało funkcji nie liczy jeszcze tej wartości.
- **Test interwencyjny — szkielet:** [eval/artifacts.py:29](/Users/klipiec/Desktop/xai-nlp-snli/eval/artifacts.py:29) — planowana podmiana przesłanki przy stałej H i pomiar zmiany prawdopodobieństwa; parametr `n_random_premises`.
- **Średnia ważność na token P/H, grupy łatwe/trudne i pełna analiza zależności:** plan w [report/sections/metodologia.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/sections/metodologia.tex) oraz [docs/Plan rozszerzenia PL.md](</Users/klipiec/Desktop/xai-nlp-snli/docs/Plan rozszerzenia PL.md>). Nie ma jeszcze pełnego pipeline’u tych obliczeń.
- **Co jest już policzalne:** modele pary/H i udział współczynników P/H, opisane wyżej. Nie należy przedstawiać ich jako gotowego M_H albo wyniku interwencji.

### Zgodność metod, stabilność, e-SNLI i ablacje

- **Szkielety zgodności:** [eval/agreement.py:12](/Users/klipiec/Desktop/xai-nlp-snli/eval/agreement.py:12) i `top_k_overlap()` — odpowiednio korelacja rang i Jaccard top-k; obie funkcje są niezaimplementowane. Nie stanowią jeszcze ewaluacji pełnych ludzkich rationales e-SNLI.
- **Stabilność — szkielet:** [eval/stability.py:12](/Users/klipiec/Desktop/xai-nlp-snli/eval/stability.py:12).
- **Agregacja — częściowa implementacja:** `aggregate_subwords_to_words()` realizuje trzy warianty, ale pełna siatka eksperymentów ablacyjnych jeszcze nie istnieje.
- **Baseline IG, logit/probability, liczba kroków:** część ustawień występuje w konfiguracji i prototypie IG; brak automatycznego porównania całej siatki wariantów.
- **Makieta ablacji:** [web/src/pages/AblationsPage.tsx:17](/Users/klipiec/Desktop/xai-nlp-snli/web/src/pages/AblationsPage.tsx:17) — dane `AGGREGATION_ABLATION` i `IG_STEPS_ABLATION` pochodzą z `mocks/stages.ts`.
- **Czasy metod:** prototyp mierzy czas IG i LIME przez `time.perf_counter()` w komórkach 6, 8 i 10 notebooka `00_prototype.ipynb`. Pełny benchmark czasu i powtórzeń wszystkich metod jest planowany.
- **Kilka seedów:** [common/seed.py:12](/Users/klipiec/Desktop/xai-nlp-snli/common/seed.py:12) i parametry seed umożliwiają powtarzalne pojedyncze uruchomienia. To nie jest jeszcze automatyczny runner pełnej macierzy niezależnych treningów i metod XAI.

## 5. Wyniki, wykresy, przykłady i źródła slajdów

### Analizy EN

- **Implementacja:** [scripts/analyze_english.py:33](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py:33) — wczytanie istniejących modeli, ponowne predykcje testowe i sprawdzenie accuracy/macro-F1 względem zapisanych metryk; skrypt nie trenuje modeli.
- **Wykresy:** w tej samej funkcji powstają rozkłady klas, porównania baseline/BiLSTM, para/H, macierze pomyłek, train/val/test i różnice BiLSTM − TF-IDF w punktach procentowych.
- **Dane wynikowe:** `results/english_analysis.json`, `results/en_majority_metrics.csv`, `results/baseline_metrics.csv`, `results/bilstm_metrics.csv`; figury w `results/figures/`.

### Analizy PL

- **Implementacja:** [scripts/analyze_polish.py:110](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py:110) — zweryfikowane przygotowane dane, checkpointy TF-IDF i zapisane raporty treningowe; cechy, rozkłady, porównania i macierze pomyłek. Macierze PL są czytane z raportów, a nie ponownie odtwarzane z checkpointów BiLSTM przez ten skrypt.
- **Wspólne funkcje wykresów:** `metric_chart()`, `feature_grid()`, `save()` oraz funkcje importowane z `analyze_baseline_features.py`.
- **Dane wynikowe:** `results/polish_analysis.json`, `results/polemo2_baseline_metrics.csv`, `results/cdsc_e_baseline_metrics.csv`, `results/polemo2_bilstm_metrics.csv`, `results/cdsc_e_bilstm_metrics.csv` oraz odpowiadające im raporty JSON.

### Przykłady zdań i cech

- **Przykłady EN wybierane do wyjaśnień baseline:** [baselines/examples.py:74](/Users/klipiec/Desktop/xai-nlp-snli/baselines/examples.py:74) i `resolve_snli_examples()`; konfiguracja zawiera przykłady ręczne i losowanie z ustalonego podziału.
- **Starszy notebook prezentacyjny:** [notebooks/01_sprint1_presentation.ipynb](/Users/klipiec/Desktop/xai-nlp-snli/notebooks/01_sprint1_presentation.ipynb) — sekcje danych, metryk, BiLSTM, lokalnych wyjaśnień LR i cech klasowych.
- **Przykłady i liczby widoczne na slajdach:** [report/prezentacje/spotkanie2/spotkanie2.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/prezentacje/spotkanie2/spotkanie2.tex) — treść ramek Beamera, w tym ręcznie wpisane teksty i tabele. Prezentacja nie pobiera tych tabel automatycznie z CSV przy kompilacji.
- **Pochodzenie przykładów PL:** `results/presentation_dataset_examples.json`; opisy przygotowania i analizy w [docs/PL - analizy.md](</Users/klipiec/Desktop/xai-nlp-snli/docs/PL - analizy.md>). Nie ma osobnego stałego skryptu przypisanego do każdej ręcznie wybranej pary ze slajdu.

### Historia i pochodzenie eksperymentów

- **Implementacja:** [common/runs.py:129](/Users/klipiec/Desktop/xai-nlp-snli/common/runs.py:129) — zapis konfiguracji, informacji Git, wejść, hashy i artefaktów przebiegu; kontrolowana publikacja wyników przez `publish()`.
- **Zgodność tuningu z danymi:** [common/runs.py:50](/Users/klipiec/Desktop/xai-nlp-snli/common/runs.py:50); [common/runs.py:92](/Users/klipiec/Desktop/xai-nlp-snli/common/runs.py:92) zapisuje ścieżki względem projektu.
- **Notatniki Colab:** [notebooks/02_colab_tune_bilstm.ipynb](/Users/klipiec/Desktop/xai-nlp-snli/notebooks/02_colab_tune_bilstm.ipynb) uruchamia tuning i eksport EN; [notebooks/03_colab_train_polish_bilstm.ipynb](/Users/klipiec/Desktop/xai-nlp-snli/notebooks/03_colab_train_polish_bilstm.ipynb) uruchamia trening PL; [scripts/package_colab_polish.py:12](/Users/klipiec/Desktop/xai-nlp-snli/scripts/package_colab_polish.py:12) przygotowuje pakiet wejściowy.
- **Ograniczenie:** wskazanie skryptu nie gwarantuje obecności jego lokalnych danych i checkpointów w nowym klonie. Artefakty `models/`, `data/` i część `results/` są przechowywane poza śledzonym kodem.

## 6. Aplikacja: od interfejsu do modelu

### Predykcja i wyjaśnienie

- **Eksplorator:** [web/src/pages/ExplorerPage.tsx:38](/Users/klipiec/Desktop/xai-nlp-snli/web/src/pages/ExplorerPage.tsx:38) i `ModelWorkbench()` — wybór zbioru, modelu, metody i podanie tekstu/pary.
- **Wywołanie backendu:** [web/src/lib/run.ts:9](/Users/klipiec/Desktop/xai-nlp-snli/web/src/lib/run.ts:9) → [web/src/lib/api.ts:168](/Users/klipiec/Desktop/xai-nlp-snli/web/src/lib/api.ts:168) → endpointy [api/main.py:242](/Users/klipiec/Desktop/xai-nlp-snli/api/main.py:242) i [api/main.py:265](/Users/klipiec/Desktop/xai-nlp-snli/api/main.py:265).
- **Wczytanie checkpointu:** [api/registry.py:38](/Users/klipiec/Desktop/xai-nlp-snli/api/registry.py:38) → `TfidfLogRegBaseline.load()` albo `BiLSTMPredictProba.load()`; przy braku artefaktu API zwraca informację o niedostępnym modelu.
- **Podświetlenia:** [web/src/lib/highlights.ts:9](/Users/klipiec/Desktop/xai-nlp-snli/web/src/lib/highlights.ts:9) oraz [web/src/components/HighlightedText.tsx](/Users/klipiec/Desktop/xai-nlp-snli/web/src/components/HighlightedText.tsx); wykres prawdopodobieństw i prezentacja wyniku w [web/src/components/ResultPanel.tsx](/Users/klipiec/Desktop/xai-nlp-snli/web/src/components/ResultPanel.tsx) oraz [web/src/components/charts.tsx](/Users/klipiec/Desktop/xai-nlp-snli/web/src/components/charts.tsx).
- **Aktualnie dostępne wyjaśnienie API:** `linear_weights`. Sama widoczność nazwy IG/LIME/SHAP w katalogu metod nie oznacza gotowego backendu.

### Wyniki, języki i postęp

- **Wyniki i galeria:** [web/src/pages/ResultsPage.tsx:125](/Users/klipiec/Desktop/xai-nlp-snli/web/src/pages/ResultsPage.tsx:125), `MetricsTable()` i `FigureGallery()`.
- **Źródła backendu:** [api/main.py:129](/Users/klipiec/Desktop/xai-nlp-snli/api/main.py:129), endpoint `/api/metrics` oraz endpointy figur wewnątrz `create_app()`; konfiguracja opisów figur w [configs/config.yaml:315](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:315).
- **Filtrowanie:** [web/src/lib/datasets.ts:2](/Users/klipiec/Desktop/xai-nlp-snli/web/src/lib/datasets.ts:2), `modelsForDataset()` i `figuresForDataset()` — wspólne filtrowanie po języku, zadaniu i zbiorze.
- **Postęp i harmonogram aplikacji:** [web/src/pages/ProgressPage.tsx:38](/Users/klipiec/Desktop/xai-nlp-snli/web/src/pages/ProgressPage.tsx:38), [api/settings.py:53](/Users/klipiec/Desktop/xai-nlp-snli/api/settings.py:53) oraz [configs/config.yaml:140](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml:140). Harmonogram jest opisem etapów, nie osobnym modelem ML.

### Porównanie pary z hipotezą i przyszłe widoki

- **Działająca logika porównania w UI:** [web/src/pages/ArtifactsPage.tsx:31](/Users/klipiec/Desktop/xai-nlp-snli/web/src/pages/ArtifactsPage.tsx:31) i `PairVsHypothesisOnly()` wywołują API dla modeli SNLI: pary TF-IDF, samej H i BiLSTM.
- **Zakres interaktywnego panelu:** lista `COMPARED` jest obecnie wpisana dla SNLI. Modele i statyczne wyniki CDSC-E są dostępne przez katalog/eksplorator i galerię; ten konkretny panel nie jest jeszcze dynamicznym porównaniem obu zbiorów NLI.
- **Makiety:** pozostałe analizy na `ArtifactsPage`, [web/src/pages/MethodComparisonPage.tsx](/Users/klipiec/Desktop/xai-nlp-snli/web/src/pages/MethodComparisonPage.tsx), `FaithfulnessPage`, `EsnliPage` i `AblationsPage` korzystają z danych przykładowych.
- **Blokada i oznaczenia:** [web/src/components/SectionCard.tsx:16](/Users/klipiec/Desktop/xai-nlp-snli/web/src/components/SectionCard.tsx:16), [web/src/components/LockedOverlay.tsx:19](/Users/klipiec/Desktop/xai-nlp-snli/web/src/components/LockedOverlay.tsx:19) oraz `SampleDataNote()` — blokada etapu i oznaczenie danych jako atrapy.
- **Prawdziwe odblokowanie metody:** wymaga implementacji, rejestracji backendu i ustawienia statusu. Samo przestawienie `locked` na `live` nie tworzy algorytmu.

## 7. Literatura i decyzje, które nie mają osobnego algorytmu

- **Lokalne/globalne XAI i wierność a zgodność z człowiekiem:** [report/sections/stan_wiedzy.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/sections/stan_wiedzy.tex); realizacja lokalnego formatu w `Explanation`, globalnych współczynników w `class_weights()` oraz planowanych ocen w `eval/`.
- **Saleem, Madsen, Atanasova:** przegląd i uzasadnienie wyboru protokołu w `report/sections/stan_wiedzy.tex` oraz [report/notes/Post-hoc Interpretability for Neural NLP - A Survey.md](</Users/klipiec/Desktop/xai-nlp-snli/report/notes/Post-hoc Interpretability for Neural NLP - A Survey.md>) i [report/notes/A Diagnostic Study of Explainability Techniques for Text Classification.md](</Users/klipiec/Desktop/xai-nlp-snli/report/notes/A Diagnostic Study of Explainability Techniques for Text Classification.md>). Nie ma osobnej „implementacji artykułu Madsena”.
- **ERASER:** [report/notes/ERASER.md](/Users/klipiec/Desktop/xai-nlp-snli/report/notes/ERASER.md); docelowe funkcje `comprehensiveness()` i `sufficiency()` wskazane wyżej.
- **Artefakty NLI, Gururangan/Poliak:** [report/sections/stan_wiedzy.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/sections/stan_wiedzy.tex) i [report/notes/Hypothesis Only Baselines in Natural Language Inference.md](</Users/klipiec/Desktop/xai-nlp-snli/report/notes/Hypothesis Only Baselines in Natural Language Inference.md>); ich konsekwencją implementacyjną jest baseline H, a docelowo również `hypothesis_mass()` i `premise_sensitivity()`.
- **Spór Jain–Wallace / Wiegreffe–Pinter:** [report/notes/Attention is not Explanation.md](</Users/klipiec/Desktop/xai-nlp-snli/report/notes/Attention is not Explanation.md>) i [report/notes/Attention is not not Explanation.md](</Users/klipiec/Desktop/xai-nlp-snli/report/notes/Attention is not not Explanation.md>). Nie odtwarzamy obecnie ich całych eksperymentów; to uzasadnienie ostrożnej oceny attention rollout.
- **RQ1–RQ4 i porównania EN/PL:** [report/sections/cel_zakres.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/sections/cel_zakres.tex) oraz [report/sections/metodologia.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/sections/metodologia.tex). Pytania badawcze są realizowane przez kilka modułów, a nie funkcje nazwane `RQ1()`–`RQ4()`.
- **Kontrola poprawności IG i zgodność z LR:** plan w metodologii i stanie wiedzy. Istnieją testy modelu LR i agregacji, ale nie ma jeszcze pełnego testu IG własne ↔ Captum ani IG/LIME/SHAP ↔ dokładne wkłady liniowe.

## 8. Szybki indeks według slajdów

Poniżej każdy slajd z finalnego planu ma wskazany pierwszy plik do otwarcia. Rozwinięcie funkcji, status i ograniczenia znajdują się w sekcjach 1–7.

- **1. Tytuł** → [report/prezentacje/spotkanie2/spotkanie2.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/prezentacje/spotkanie2/spotkanie2.tex). Tytuł i metadane prezentacji; bez osobnego algorytmu.
- **2. Plan prezentacji** → [report/prezentacje/spotkanie2/spotkanie2.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/prezentacje/spotkanie2/spotkanie2.tex). Kolejność sekcji Beamera.
- **3. Cel projektu** → [report/sections/cel_zakres.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/sections/cel_zakres.tex). Cel i pytania badawcze; szczegóły implementacji w modułach opisanych wyżej.
- **4. Dzisiaj = Etap 2 (Fundament)** → [configs/config.yaml](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml). Katalog obecnych i planowanych funkcji; rzeczywisty stan potwierdzają moduły modeli i explain/.
- **5. XAI: lokalne vs globalne - definicje** → [baselines/tfidf_lr.py](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py). class_weights() jako opis globalny i explain_linear() jako wyjaśnienie lokalne.
- **6. Dlaczego wybraliśmy metody lokalne?** → [report/sections/stan_wiedzy.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/sections/stan_wiedzy.tex). Literatura i wybór metod lokalnych; bez osobnego algorytmu przeglądu.
- **7. Jak oceniać wyjaśnienia - ERASER** → [eval/faithfulness.py](/Users/klipiec/Desktop/xai-nlp-snli/eval/faithfulness.py). Szkielety comprehensiveness() i sufficiency().
- **8. ERASER - pułapki (dlaczego dwie strategie)** → [eval/faithfulness.py](/Users/klipiec/Desktop/xai-nlp-snli/eval/faithfulness.py). Interfejs delete/mask; punkty odniesienia w explain/ są szkieletami.
- **9. Artefakty hipotezy w NLI** → [baselines/tfidf_lr.py](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py). train_hypothesis_only(); przyszłe M_H i interwencja w eval/artifacts.py.
- **10. Attention is not Explanation (Jain & Wallace, 2019)** → [report/notes/Attention is not Explanation.md](</Users/klipiec/Desktop/xai-nlp-snli/report/notes/Attention is not Explanation.md>). Uzasadnienie metodologiczne; nie reprodukcja pełnego badania.
- **11. Attention is not not Explanation (Wiegreffe & Pinter, 2019)** → [report/notes/Attention is not not Explanation.md](</Users/klipiec/Desktop/xai-nlp-snli/report/notes/Attention is not not Explanation.md>). Dyskusja; rollout w explain/attention.py pozostaje szkieletem.
- **12. Literatura → decyzje - dlaczego tak?** → [report/sections/metodologia.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/sections/metodologia.tex). Powiązania literatury z protokołem; implementacje wskazane w sekcjach 1–4.
- **13. Decyzje metodologiczne - co i dlaczego** → [neural/encoding.py](/Users/klipiec/Desktop/xai-nlp-snli/neural/encoding.py). Obecny wariant P/H; pozostałe decyzje i status XAI w sekcjach 2–4.
- **14. Zadania i zbiory EN/PL** → [common/tasks.py](/Users/klipiec/Desktop/xai-nlp-snli/common/tasks.py). DATASETS: język, zadanie, klasy i źródło.
- **15. Protokół porównań EN/PL** → [common/tasks.py](/Users/klipiec/Desktop/xai-nlp-snli/common/tasks.py). Rozdzielenie zbioru od języka i rodziny zadania; protokół w metodologii.
- **16. SST-2 - przykłady** → [data_io/sst2.py](/Users/klipiec/Desktop/xai-nlp-snli/data_io/sst2.py). load_sst2_splits(); teksty na slajdzie są wpisane w spotkanie2.tex.
- **17. PolEmo2.0-IN - przykłady** → [data_io/polemo2.py](/Users/klipiec/Desktop/xai-nlp-snli/data_io/polemo2.py). load_polemo2_splits(); fragmenty dokumentów na slajdzie w spotkanie2.tex.
- **18. SNLI - przykłady (ta sama premisa)** → [data_io/snli.py](/Users/klipiec/Desktop/xai-nlp-snli/data_io/snli.py). load_snli_splits(); przykładowe P/H wpisane w źródle slajdu.
- **19. CDSC-E - przykłady** → [data_io/cdsc_e.py](/Users/klipiec/Desktop/xai-nlp-snli/data_io/cdsc_e.py). load_cdsc_e_splits(), jawny kierunek; przykłady w źródle slajdu.
- **20. Podziały i rozkłady klas - EN** → [scripts/analyze_english.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py). Liczebności i wykresy rozkładów klas EN.
- **21. Podziały i rozkłady klas - PL** → [scripts/analyze_polish.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py). Liczebności i wykresy rozkładów klas PL.
- **22. Podział danych: co sprawdziliśmy?** → [data_io/validation.py](/Users/klipiec/Desktop/xai-nlp-snli/data_io/validation.py). validate_split_separation(); grupowanie SST-2 w data_io/sst2.py.
- **23. TF-IDF + LR - przypomnienie** → [baselines/tfidf_lr.py](/Users/klipiec/Desktop/xai-nlp-snli/baselines/tfidf_lr.py). _build_pipeline(), fit(), explain_linear().
- **24. Wyniki TF-IDF + LR - EN** → [scripts/train_baselines.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/train_baselines.py). Trening i metryki EN; obliczenia w TfidfLogRegBaseline.evaluate().
- **25. Wyniki TF-IDF + LR - PL** → [baselines/polish_training.py](/Users/klipiec/Desktop/xai-nlp-snli/baselines/polish_training.py). train_polish_baselines(), warianty pary/H i majority.
- **26. Metryki baseline - EN** → [scripts/analyze_english.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py). baseline_metrics i wykresy EN.
- **27. Metryki baseline - PL** → [scripts/analyze_polish.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py). baseline_metrics i wykresy PL.
- **28. SNLI: para vs hyp-only** → [scripts/analyze_english.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py). Wykres snli_pair_vs_hypothesis_metrics.png.
- **29. CDSC-E: para vs tylko hipoteza** → [scripts/analyze_polish.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py). Wykres cdsc_e_pair_vs_hypothesis.png.
- **30. SST-2 - cechy per klasa** → [scripts/analyze_english.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py). _analyze_model() i feature_grid() dla SST-2.
- **31. PolEmo2.0-IN - cechy czterech klas** → [scripts/analyze_polish.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py). feature_grid() dla PolEmo.
- **32. SNLI hyp-only - artefakty leksykalne** → [scripts/analyze_english.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py). _analyze_model() dla wariantu SNLI H.
- **33. CDSC-E: cechy modelu tylko hipotezy** → [scripts/analyze_polish.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py). _analyze_model() dla wariantu CDSC-E H.
- **34. SNLI para: skąd biorą się silne wagi?** → [scripts/analyze_baseline_features.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_baseline_features.py). _segment_share(), _analyze_model() i _plot_segment_share() dla SNLI.
- **35. CDSC-E: premisa i hipoteza w wagach** → [scripts/analyze_polish.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py). _plot_segment_share() dla CDSC-E; funkcja pochodzi z analyze_baseline_features.py.
- **36. Architektura BiLSTM** → [neural/bilstm.py](/Users/klipiec/Desktop/xai-nlp-snli/neural/bilstm.py). BiLSTMClassifier.__init__() i forward().
- **37. Jak uczymy i oceniamy BiLSTM?** → [neural/training.py](/Users/klipiec/Desktop/xai-nlp-snli/neural/training.py). train_bilstm(), evaluate_loader(); tuning w scripts/tune_bilstm.py.
- **38. Co oznacza obcięcie tekstu?** → [neural/encoding.py](/Users/klipiec/Desktop/xai-nlp-snli/neural/encoding.py). encode_pair(); raporty w input_coverage() i input_length_report().
- **39. Wyniki BiLSTM - EN** → [scripts/train_bilstm.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/train_bilstm.py). Trening EN i zapis bilstm_metrics.csv; wykres w analyze_english.py.
- **40. Wyniki BiLSTM - PL** → [neural/polish_training.py](/Users/klipiec/Desktop/xai-nlp-snli/neural/polish_training.py). Trening PL, metryki i raport klasowy; wykres w analyze_polish.py.
- **41. TF-IDF vs BiLSTM - EN** → [scripts/analyze_english.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py). Porównania testowe TF-IDF/BiLSTM EN.
- **42. TF-IDF vs BiLSTM - PL** → [scripts/analyze_polish.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py). Porównania testowe TF-IDF/BiLSTM PL.
- **43. Różnice BiLSTM − TF-IDF - EN** → [scripts/analyze_english.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py). Różnice metryk mnożone przez 100, w p.p.
- **44. Różnice BiLSTM − TF-IDF - PL** → [scripts/analyze_polish.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py). Różnice metryk mnożone przez 100, w p.p.
- **45. SST-2: analiza pomyłek** → [scripts/analyze_english.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py). Odtworzenie predykcji i macierz SST-2.
- **46. PolEmo: analiza pomyłek** → [scripts/analyze_polish.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py). Wizualizacja zapisanych macierzy PolEmo.
- **47. SNLI: analiza pomyłek** → [scripts/analyze_english.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_english.py). Odtworzenie predykcji i macierz SNLI.
- **48. CDSC-E: analiza pomyłek** → [scripts/analyze_polish.py](/Users/klipiec/Desktop/xai-nlp-snli/scripts/analyze_polish.py). Wizualizacja zapisanych macierzy CDSC-E; recall w raporcie treningowym.
- **49. Wnioski z dotychczasowych wyników** → [report/sections/dyskusja.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/sections/dyskusja.tex). Interpretacja wyników; liczby pochodzą z raportów i skryptów analitycznych.
- **50. Aplikacja: stan na Etap 2** → [web/src/pages/ExplorerPage.tsx](/Users/klipiec/Desktop/xai-nlp-snli/web/src/pages/ExplorerPage.tsx). Eksplorator; endpointy predict/explain w api/main.py.
- **51. Aplikacja: postęp EN/PL** → [web/src/pages/ProgressPage.tsx](/Users/klipiec/Desktop/xai-nlp-snli/web/src/pages/ProgressPage.tsx). Mapa funkcji; wyniki w ResultsPage i porównanie SNLI w ArtifactsPage.
- **52. Harmonogram projektu** → [configs/config.yaml](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml). app.stages i app.features; opis etapów w spotkanie2.tex.
- **53. Pełny protokół EN/PL: kolejny etap** → [configs/config.yaml](/Users/klipiec/Desktop/xai-nlp-snli/configs/config.yaml). Próby i ustawienia przyszłego protokołu; realizacja częściowa, status w sekcjach 1–4.
- **54. Podsumowanie** → [report/prezentacje/spotkanie2/spotkanie2.tex](/Users/klipiec/Desktop/xai-nlp-snli/report/prezentacje/spotkanie2/spotkanie2.tex). Podsumowanie prezentacji, bez osobnego algorytmu.
