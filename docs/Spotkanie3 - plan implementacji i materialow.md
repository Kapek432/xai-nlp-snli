# Spotkanie 3 - plan implementacji i materiałów

Spotkanie 2 zakończone; użytkownik potwierdził brak nowych uwag prowadzącego i zmian zakresu. Prace wykonujemy w kolejności zależności, bez dat i sztywnych okien czasowych.

**Cel:** na spotkaniu 3 pokazać przejście od klasyfikacji i wag TF-IDF do działających, porównywalnych wyjaśnień modeli neuronowych EN/PL, z dowodami poprawności implementacji i pierwszymi pomiarami wierności.

**Status dokumentu:** plan zaakceptowany do rozpoczęcia implementacji. Bieżące wykonanie i wyniki kontroli opisuje [postęp Etapu 3](Etap3%20-%20postep.md). Nazwy niewdrożonych plików i interfejsy poniżej pozostają propozycjami. Przygotowanie próbek nie jest jeszcze treningiem ani ewaluacją XAI.

## 1. Punkt wyjścia przed implementacją

- Dane SST-2, SNLI, PolEmo2.0-IN i CDSC-E oraz lokalne przygotowane pliki. Kierunek CDSC-E jest ustalony: B = przesłanka, A = hipoteza.
- Sześć lokalnych checkpointów TF-IDF: cztery modele zbiorów oraz dwa warianty NLI tylko na hipotezie. Cztery checkpointy BiLSTM scratch, dla NLI w wariancie A: jedna sekwencja P + separator + H. Istnieją metryki i manifesty wcześniejszych treningów; obecność plików nie zastępuje nowego testu ich odtwarzania.
- Działającą strukturę API i UI, wspólny `PredictProbaModel`, `Explanation`, offsety i segmenty atrybucji, mechanizm wersjonowanych runów w `common/runs.py` oraz przygotowanie paczki Colab.
- Prototyp notebookowy IG/LIME i lokalny gotowy checkpoint SST-2 w `models/hf/distilbert-sst2`. Nie jest to jeszcze wspólny pipeline ani komplet własnych fine-tuningów EN/PL.
- Materiały spotkania 2 w `report/prezentacje/spotkanie2/`, w tym zapowiedzi zakresu na slajdach 52-54.

## 2. Braki rozpoznane przed implementacją

- `explain/ig.py`, `lime_expl.py`, `shap_expl.py`, `attention.py`, `occlusion.py`, `grad_x_input.py` i `random_baseline.py` zawierają szkielety zgłaszające `NotImplementedError`.
- `eval/faithfulness.py` nie liczy jeszcze comp/suff. Moduł artefaktów NLI również pozostaje szkieletem na późniejszy etap.
- `api/registry.py` ma loadery wyłącznie TF-IDF i BiLSTM; cztery transformery w configu mają `path: null`. `api/main.py` rejestruje tylko wyjaśnienia liniowe.
- `common/words.py` scala tokeny według prefiksu `##`. To nie wystarcza jako wspólny adapter WordPiece/BPE i oryginalnych słów EN/PL.
- `BiLSTMPredictProba.predict_proba()` wyłącza gradienty i zwraca NumPy. IG potrzebuje osobnej ścieżki tensorowej do embeddingów i logitów; samo `predict_proba` wystarczy do LIME/SHAP, ale nie do metod gradientowych.
- Nie ma jeszcze obsługi embeddingów pretrained ani bi-encodera B. Warianty muszą zachować możliwość odczytu obecnych checkpointów.
- `MethodComparisonPage.tsx` i `FaithfulnessPage.tsx` czytają dane demonstracyjne z `web/src/mocks/`. Samo ustawienie `live` w configu nie wdroży porównań.
- Starszy `docs/Plan realizacji.md` zawiera historyczny plan EN. Obowiązujący pełny zakres wyznaczają `docs/Plan rozszerzenia PL.md`, `docs/decisions.md`, `docs/Harmonogram.tex` i końcowe materiały spotkania 2.

## 3. Zakres i proponowana kolejność

Rekomendacja: budować wspólną pionową ścieżkę od wejścia przez model i wyjaśnienie do metryki i UI, a następnie rozszerzać ją na wszystkie cztery zbiory oraz właściwe warianty. Równolegle czasowo mogą trwać treningi GPU, gdy lokalnie implementujemy i weryfikujemy metody. Organizacyjnie zachowujemy wspólną kolejkę zadań bez stałych przypisań do osób.

Alternatywa polegająca na wykonaniu wszystkich treningów przed XAI opóźnia wykrycie problemów z gradientami, tokenizacją i kosztem metod. Rozpoczęcie od samego UI nie daje wyników badawczych. Dlatego najpierw kontrakt i mały przebieg end-to-end, następnie rozszerzenie i eksperymenty.

**Zakres na spotkanie 3:** wszystkie rodziny modeli EN/PL, wdrożone warianty embeddingów i B z pierwszymi porównaniami, wszystkie zadeklarowane metody we właściwych rodzinach, testy RQ2, pierwsze comp/suff dla EN/PL, działające porównanie metod w aplikacji. Wyniki wstępne mają jawne liczebności i seedy.

**Pełny zakres do oddania pozostaje bez zmian:** cała macierz, trzy seedy treningów 42/43/44, powtórzenia metod losowych 101/102/103, pełne próbki 872/1000/722/1000 oraz wspólna próba 250 dla wolnych metod, cztery osie ablacji, artefakty SNLI/CDSC-E i e-SNLI EN. Kolejność prac nie oznacza redukcji tego zakresu.

## 4. Zasady wspólne i kryteria jakości

- Trening na train; tuning, limity wejścia, wybór checkpointu i protokołu na val. Test nie służy do dobierania konfiguracji ani wybierania korzystnych metod.
- Jakość klasyfikacji: pełny test, accuracy, macro-F1 i wyniki klasowe. Dla CDSC-E obowiązkowo kontekst baseline'u większościowego. Wyższy wynik transformera jest hipotezą, a nie warunkiem uznania implementacji za poprawną.
- Wersjonowane `test_explain`: SST-2 872, SNLI 1000, PolEmo 722, CDSC-E 1000; `test_explain_slow`: 250 na zbiór, zawarte w większej próbie. Wszystkie metody porównujemy także na wspólnych 250 ID. Pilotażowe PL 200/50 i dotychczasowe manifesty pozostają nienadpisane.
- Seedy treningów 42/43/44 i metod losowych 101/102/103. Powtórzenia na tym samym przykładzie nie stają się niezależnymi przykładami w bootstrapie.
- Wyjaśniamy klasę wybraną na oryginalnym wejściu. Klasa pozostaje stała podczas perturbacji. Metadane rozróżniają logit/probability i wersję modelu.
- Jedna definicja słowa, offsety Unicode i segmenty P/H. Obcięte fragmenty nie trafiają do rankingu, mianownika k% ani pozornego wyjaśnienia. Zachowujemy informację o pokryciu wejścia.
- Comp/suff dla k = 1, 5, 10, 20, 50%, obie strategie delete/mask. Znaczenie maski dla każdej rodziny modelu opisujemy jawnie; OOV w TF-IDF nie jest natywną maską transformera.
- Bootstrap 1000 resampli, CI 95%, sparowane porównania metod na tych samych ID. Oddzielamy niepewność po przykładach od zmienności treningów i metod.
- Każdy wynik ma dataset, run/checkpoint, seed, ID przykładu, metodę, parametry, target, truncation, czas i sprzęt. Cache uwzględnia te elementy. Małe podsumowania i figury przechowujemy oddzielnie od dużych wyników per przykład.
- Nie wymuszamy pełnej macierzy niepasujących metod: rollout tylko transformery; IG i gradient × input tylko modele różniczkowalne. Atrybucje n-gramów TF-IDF wymagają jawnego przejścia do wystąpień słów przed oceną top-k.

## 5. Kolejka implementacji

Przy wdrażaniu każdego pakietu: najpierw test niebanalnej logiki i potwierdzenie jego niepowodzenia, potem implementacja i test przechodzący, następnie test regresji obszaru oraz osobny spójny commit. Poniższe pliki testowe są planowane, o ile nie istnieją. Dokładne wywołania zewnętrznych bibliotek należy sprawdzić w aktualnej dokumentacji przez Context7 przed implementacją; ten dokument nie ustala niezweryfikowanej składni ich API.

### P0. Zamrożenie protokołu i rejestr eksperymentów

**Pliki:** `configs/config.yaml`, `common/runs.py`, `data_io/prepared.py`, nowy `scripts/prepare_explain_subsets.py`, nowe `tests/test_explain_subsets.py`, dokument decyzji dla Etapu 3.

- [ ] Zapisać dokładną macierz modeli, embeddingów, A/B, seedów i metod oraz siatkę czterech ablacji. Brakujące wartości ustalać na walidacji; nie dziedziczyć przypadkowych ustawień prototypu jako decyzji badawczej.
- [x] Przygotować wersjonowane próbki pełne i slow bez modyfikacji danych dawnych runów. Zapisać ID, hashe, liczebności klas i relację zagnieżdżenia. Wersja lokalna: `data/processed/xai/full_v1/`; podsumowanie: `results/explain_subsets_summary.json`.
- [x] Ustalić identyfikator wariantu oraz układ checkpointów/metryk dla wielu runów, wykorzystując istniejący `ExperimentRun`. Oddzielić trening modelu od runu XAI. Wdrożone `ExperimentIdentity`, przestrzenie wyników i checkpointów oraz rejestr planowanych definicji.
- [x] Sprawdzić rozłączność względem train/val, deterministyczność ID, poprawne liczebności i nienadpisanie historycznych artefaktów. Kontrola dotyczy identycznych wejść; powtórzenia wewnątrz oficjalnego testu są zachowane i raportowane.

**Odbiór:** jawna lista wszystkich zaplanowanych runów i odtwarzalne próbki. Dotychczasowe wyniki nadal odczytywane.

### P1. Wspólne słowa, perturbacje i ścieżka gradientowa

**Pliki:** `common/interface.py`, `common/words.py`, nowy `common/perturbations.py`, `neural/bilstm.py`, `neural/encoding.py`; `tests/test_words.py`, nowe `tests/test_perturbations.py` i `tests/test_gradient_adapter.py`.

**Kontrakt:** opis zakodowanego wejścia zawiera identyfikatory tokenów, maski, mapę token -> słowo, offsety, segmenty, flagi tokenów specjalnych i truncation. Adapter gradientowy udostępnia tensorowy forward od embeddingów do logitów przy niezmienionych maskach i długościach. Zwykłe `predict_proba` zachowuje dotychczasowy kontrakt.

- [x] Rozszerzyć mapowanie przez offsety/identyfikatory słów; zachować adapter starych wywołań WordPiece. Rzeczywiste tokenizery EN i PL oraz przypadki normalizacji sprawdzone w P2.
- [x] Zaimplementować perturbacje wystąpień słów w tekście lub parze, z zachowaniem kolejności i granic P/H. Dostępne ceil k%, remisy według kolejności i jawny ranking signed/absolute; wybór rankingu w eksperymentach należy do protokołu P0.
- [ ] Dla IG interpolować tylko embeddingi treści; tokeny specjalne pozostają stałe. Maska i długości pochodzą z oryginalnego wejścia, aby baseline PAD nie usuwał ścieżki gradientowej ani nie zmieniał poolingu.
- [ ] Testować polskie znaki, powtarzające się słowa, interpunkcję, pusty tekst/segment, oba segmenty o tym samym słowie, truncation i przejście offsetów Unicode do UTF-16 w UI.
- [x] Potwierdzić zgodność predykcji zwykłej i tensorowej oraz niezerowe, skończone gradienty BiLSTM. CPU i backward CUDA sprawdzone; import z Colaba: 77 testów bez błędów i skipów na Tesli T4.

**Odbiór:** te same słowa trafiają do heatmapy, perturbacji i top-k; tensorowy forward odtwarza predykcję. To zależność dla P4-P6.

Stan: adapter BiLSTM, stałe maski, baseline i gradienty na CPU zweryfikowane na czterech lokalnych checkpointach. Porównanie z kodem sprzed zmian nie wykazało różnic predykcji na sprawdzonych przykładach. Test CUDA i zgodność IG CPU/GPU zostały potwierdzone zweryfikowanym importem z Tesli T4. Rzeczywiste tokenizery transformerów EN/PL oraz offsety sprawdzone w P2. Szczegóły w dokumencie postępu.

### P2. DistilBERT EN i HerBERT PL

**Pliki:** nowe `neural/transformer.py`, `neural/transformer_training.py`, `scripts/train_transformers.py`, notebook Colab; istniejące `common/runs.py`, `api/registry.py`, `configs/config.yaml`; nowe `tests/test_transformer.py` i `tests/test_transformer_training.py`.

**Kontrakt:** wrapper z `predict_proba(TextBatch)`, uporządkowanymi etykietami, pokryciem wejścia i adapterem gradientowym z P1; zapis/odczyt checkpointu wraz z tokenizerem, konfiguracją i manifestem. Loader rodziny w rejestrze zwraca ten wrapper.

- [x] Wykonać mały smoke test treningu, zapisu/odczytu, batchowania, mapowania klas i obu typów wejścia. Testy jednostkowe używają małego lokalnego modelu; pobranie/trening właściwych checkpointów to osobny test integracyjny.
- [x] Dodać konfiguracje i osobny fine-tuning DistilBERT dla SST-2 i SNLI oraz HerBERT dla PolEmo i CDSC-E. Rewizje źródeł i etykiety zapisać jawnie. Gotowy checkpoint SST-2 oznaczać jako prototyp/referencję, dopóki nie odpowiada protokołowi własnego treningu.
- [ ] Zachować tuning na val i pełny budżet EN/PL. Dla PL kontynuować selekcję przez macro-F1; nie wymagać zwycięstwa nad baseline'em. Dla limitów HerBERT-a zmierzyć pokrycie i pamięć na train/val.
- [ ] Sprawdzić prawdopodobieństwa, sumę do 1, round-trip checkpointu i zgodność klas w API. Sprawdzić dostępność macierzy attention dla konkretnego backendu przed wdrożeniem rollout.
- [x] Uruchomić treningi i replikacje 42/43/44 zgodnie z rejestrem; metryki policzyć na pełnym przygotowanym teście bez używania go do dalszego doboru. Zweryfikowano wszystkie 12 wyników w odebranych archiwach.
- [ ] Zestawić wyniki fine-tuningów z porównywalnymi baseline'ami i ich protokołami; dokończyć kontrolę w aplikacji; wszystkie seedy są już dostępne lokalnie.

**Odbiór:** cztery zadania mają rzeczywiste checkpointy, metryki, manifesty, predykcje w aplikacji i zgodne mapowanie słów. P2 nie czeka na ukończenie wszystkich metod XAI.

Stan: wspólny wrapper, native/embedding forward, attention i zapis/odczyt są wdrożone. Zweryfikowano istniejący prototyp DistilBERT SST-2 i rzeczywisty tokenizer HerBERT-a. Procedury strojenia i treningu oraz paczka Colab dla wszystkich czterech zbiorów są gotowe: [instrukcja treningu](Etap3%20-%20trening%20transformerow%20Colab.md). Odebrano i zweryfikowano wszystkie cztery archiwa: 32 próby strojenia i 12 własnych fine-tuningów GPU dla seedów 42/43/44, zgodnych z zamrożoną paczką 61c4eb3. Metryki obejmują pełne przygotowane splity. Po zwolnieniu miejsca zaimportowano wszystkie checkpointy 42/43/44 wraz z pełnymi historiami strojenia, selekcji i końcowych treningów; oryginalne ZIP-y zachowano. Kontrola predykcji i integracja w aplikacji są osobnymi warunkami odbioru; P2 nie jest jeszcze zamknięty. Dowody i liczebności: results/transformer_training_archives_verification.json oraz results/transformer_training_local_import.json.

### P3. Embeddingi pretrained i bi-encoder B

**Pliki:** nowy `neural/embeddings.py`, nowy `neural/biencoder.py`, istniejące moduły treningu, skrypty train/tune i paczki Colab; `tests/test_bilstm.py`, nowe `tests/test_embeddings.py` i `tests/test_biencoder.py`.

- [x] Dodać inicjalizację GloVe EN i fastText EN/PL. Rzeczywiste pliki zweryfikowano, zarejestrowano ich hashe i zmierzono pokrycie train/val; PAD/UNK i aktualizowanie wag są jawne. Używamy lookupu słownikowego, bez subwordów. [Źródła i pomiar](Etap3%20-%20rzeczywiste%20embeddingi%20i%20pilot%20BiLSTM.md).
  - [x] Loader lokalnych GloVe/fastText `.vec`, integracja treningowa, metadane pokrycia, freeze i zgodność checkpointów. [Zakres i ograniczenia](Etap3%20-%20embeddingi%20pretrained.md). Katalog, rzeczywiste pliki, pomiar pokrycia i runner wariantów są przygotowane.
- [ ] Porównać scratch/GloVe/fastText dla EN oraz scratch/fastText dla PL przy ustalonej architekturze. Zachować budżet tuningu; jawnie raportować różnice wymiarów i liczby parametrów.
  - [x] Osobny [runner wariantów](Etap3%20-%20runner%20wariantow%20BiLSTM.md): wspólne 300d i 16 prób/warunek, selekcja train/val, trzy końcowe seedy, weryfikowane wznowienie ukończonych prób i checkpointy poza legacy. Pełne treningi zostały wykonane i odebrane; wyniki opisuje [porównanie BiLSTM](Etap3%20-%20porownanie%20treningow%20BiLSTM.md).
  - [x] Przygotować przenośny pakiet i program pilota CUDA/VRAM dla 15 wariantów. [Pakiet i lokalna kontrola](Etap3%20-%20pakiet%20BiLSTM%20i%20pilot%20CUDA.md); [Rzeczywista kontrola GPU 15/15 została odebrana](Etap3%20-%20odbior%20pilota%20CUDA%20BiLSTM.md); [Trwałe wznowienie między VM](Etap3%20-%20trwaly%20postep%20treningow%20BiLSTM.md) jest wdrożone, a pełna macierz 240 prób tuningu i 45 końcowych treningów została odebrana ze zweryfikowanego backupu Drive.
- [x] Dodać B: osobne kodowanie P i H przez współdzielony encoder, konkatenacja u, v, |u-v|, u*v i jawny zapis architektury w checkpoincie. [Implementacja i weryfikacja CPU](Etap3%20-%20bi-encoder%20B.md). Właściwe treningi CUDA i pierwsze porównanie A/B zostały odebrane. Kwalifikacja ilościowego IG dla nowych checkpointów B pozostaje otwarta.
- [ ] Porównać A/B na SNLI i CDSC-E przy tym samym embeddingu i protokole zgodnie z macierzą P0. Zapewnić gradienty i mapę P/H również dla B.
- [ ] Testować inicjalizację wag, pokrycie, rozdzielenie segmentów, zapis/odczyt wariantów, zgodność starych checkpointów oraz własne model ID w API.

**Odbiór na #3:** warianty wdrożone, pierwsze uczciwe porównania z liczebnością przebiegów. Pełne porównania wszystkich zadeklarowanych wariantów i seedów pozostają obowiązkowe w kolejnej fazie.

### P4. Metody XAI i dowody poprawności RQ2

**Pliki:** istniejące `explain/*.py`, `common/interface.py`; nowe `tests/test_ig.py`, `tests/test_explainers.py`, `tests/test_attention.py` oraz notebook kontroli poprawności.

**Kontrakt:** metody zwracają `list[Explanation]` z offsetami, segmentami i stałym targetem. Metadane zawierają seed, parametry, skalę wyjścia, baseline, kroki i czas. Parametry target/seed muszą być dostępne także w metodach perturbacyjnych; obecne szkielety nie mają pełnego kontraktu.

- [x] Wdrożyć random i occlusion jako punkty odniesienia oraz sprawdzić perturbacje, widoczne słowa i stały target. Zweryfikować małe modele obu rodzin i cztery zapisane BiLSTM.
- [x] LIME wdrożyć na działającym `predict_proba`, perturbując obie części NLI i rozróżniając wystąpienia słów.
- [x] Zaimplementować gradient × input, własne IG i wariant Captum na wspólnej ścieżce tensorowej. Przy porównaniu obu IG wyrównać baseline, target, sposób całkowania i liczbę kroków.
- [ ] Zatwierdzić ilościowy protokół IG dla nowych wariantów B. Pełna walidacja Gaussa 256/1024 dała 48/90 sukcesów; stała konfiguracja nie została przyjęta globalnie. [Analiza i decyzja](Etap3%20-%20analiza%20Gaussa%20B%20BiLSTM.md). [Ograniczony pilot doprecyzowania](Etap3%20-%20pilot%20doprecyzowania%20IG%20BiLSTM.md) dał 2/5 sukcesów, jedno wyczerpanie rozdzielczości i dwa timeouty. [Kontrakt statusów](Etap3%20-%20statusy%20numeryczne%20IG.md) podłączono do [runnera diagnostycznego B](Etap3%20-%20runner%20diagnostyczny%20IG%20B.md). Pełna macierz 90/90 prób przeszła audyt końcowy: 81 zaliczonych, pięć niepowodzeń numerycznych i cztery timeouty, bez błędów wykonania. [Projekcja słowna i comp/suff](Etap3%20-%20IG%20B%20na%20slowach%20i%20comp%20suff.md) są odebrane dla 81 dostępnych przypadków val; dziewięć wyników pozostaje niedostępnych ilościowo. Protokół nie został przyjęty globalnie. Pokrycie top5 nie zastępuje kryteriów dokładności; P4 pozostaje otwarty.
- [x] Wykonać test analityczny na modelu liniowym, zupełność względem różnicy wyjścia, zgodność own/Captum i wykres błędu dla rosnącego m. [Kontrola IG EN/PL](Etap3%20-%20kontrola%20poprawnosci%20IG.md), po jednym przykładzie na osiem modeli; przyszłe warianty wymagają własnych kontroli. Kontrolę zupełności liczyć na surowych atrybucjach przed mean/max i wizualną normalizacją; dla raportowanego tekstu uwzględnić wykluczenie tokenów specjalnych.
- [ ] Sprawdzić dokładne współczynnik × cecha dla LR w przestrzeni cech. Nie utożsamiać bez dowodu n-gramów z atrybucjami słów ani aproksymacji LIME/SHAP z dokładnym rozwiązaniem.
- [x] Dodać SHAP z zapisanym wariantem algorytmu/maskera i budżetem; kontrolować minimalny dopuszczalny budżet dla długości wejścia. Nie zakładać, że `max_evals: 200` z obecnego configu wystarczy dla wszystkich opinii.
- [x] Dodać rollout: jawne łączenie głów, residual, normalizacja i wybór źródłowego tokenu klasyfikacji. Oznaczyć, że jest to metoda bez bezpośredniej zależności od klasy, jeśli taki wariant implementujemy.
- [x] Wykonać pilotaż kosztu na 10 walidacyjnych wejściach różnych długości każdego zbioru: cztery własne transformery seedu 42, siedem metod, czasy wyjaśnień i comp/suff oraz RSS izolowanych procesów CPU. [Raport pilota](Etap3%20-%20pilot%20kosztu%20XAI.md) obejmuje 280 wyjaśnień i 2800 rekordów.
- [x] Przygotować cztery paczki trzech checkpointów i notebook z kontrolą CUDA, pilotażem GPU, częściowym eksportem i wznowieniem: [ewaluacja XAI Colab](Etap3%20-%20ewaluacja%20XAI%20Colab.md). Rzeczywiste przebiegi GPU wymagają wykonania w Colabie.
- [ ] Dokończyć integracyjne smoke testy docelowych wariantów, w tym adaptera B. Przed dużymi przebiegami GPU powtórzyć pomiar kosztu we właściwym środowisku; lokalny pilot nie wyznacza czasów ani VRAM Colaba.

**Odbiór:** wszystkie zapowiedziane metody działają tam, gdzie mają zastosowanie; poprawność IG potwierdzają testy i wykres, a nie wygląd heatmapy. Własne IG vs Captum to kontrola implementacji, nie powód podwajania każdej produkcyjnej ewaluacji.

Stan: IG own/Captum działa przez adaptery BiLSTM/transformerów. Random, occlusion delete/mask, gradient × input i LIME są wdrożone ze wspólnymi widocznymi słowami, offsetami i stałym targetem; kontrola obejmuje analityczny model oraz cztery istniejące checkpointy BiLSTM. Są testy IG, kontrola targetu i zupełności oraz diagnostyczne przebiegi. SHAP PermutationExplainer z grą wystąpień i kontrolą budżetu oraz class-independent attention rollout są wdrożone i podłączone do runnera; [warianty i weryfikacja](Etap3%20-%20SHAP%20i%20rollout.md). Integracja w aplikacji, pozostałe dowody P4 i pełna ewaluacja XAI pozostają otwarte. [Gradient × input i LIME](Etap3%20-%20gradient%20i%20LIME.md) mają osobne testy, metadane dopasowania i obsługę runnera.

### P5. Wierność i odtwarzalny runner

**Pliki:** `eval/faithfulness.py`, nowy `eval/bootstrap.py`, nowy `scripts/evaluate_explanations.py`, moduł zapisu wyników; nowe `tests/test_faithfulness.py`, `tests/test_bootstrap.py`, `tests/test_explanation_runs.py`.

**Kontrakt:** zapis per przykład: identyfikatory datasetu/runu/próby, target, metoda/seed, k, strategia, bazowe i perturbowane prawdopodobieństwa, comp/suff, czas, parametry. Podsumowania powstają z tych rekordów, bez ponownego generowania atrybucji.

- [x] Zaimplementować comp i suff z niezmienną klasą, delete/mask i ustaloną zasadą top-k. Nie obcinać ujemnych wyników do zera. Wyjaśnić kierunek interpretacji obu metryk i ograniczenia perturbacji OOD.
- [x] Testować ręcznie policzony model, przypadek zmiany klasy po perturbacji, puste/zbyt krótkie wejścia, remisy, zerowe ważności i spójność maskowania P/H.
- [x] Dodać kontroler CLI z automatycznymi trwałymi kopiami poza VM i wznowieniem; [instrukcja](Etap3%20-%20trwaly%20postep%20Colab%20CLI.md). Nie zmniejsza zakresu badań ani nie zwiększa przydziału GPU.
- [x] Dodać batchowanie, zapis postępu i wznowienie bez duplikatów. Cache nie może łączyć checkpointów, seedów, baseline'ów ani strategii usuwania.
- [x] Dodać CI i sparowane różnice na wspólnych ID. Nie mieszać wariancji między seedami z bootstrapem po przykładach.
- [x] Odebrać kompletny pierwszy przebieg transformer SST-2: 39 jobów badawczych, 7 jobów pilota GPU oraz warunkowy bootstrap i sparowane kontrasty z randomem. [Wyniki i zakres](Etap3%20-%20wyniki%20XAI%20SST2.md).
- [ ] Wykonać kolejne pierwsze przebiegi: PolEmo oraz oba NLI, z minimum jedną gradientową i jedną perturbacyjną metodą oraz random/occlusion. To pierwsze wyniki, nie zamiennik docelowej macierzy wszystkich metod.
- [ ] W kolejnych runach rozszerzyć wyniki na całą macierz; pełne próbki szybkich metod i wspólne 250 dla porównań obejmujących wolne metody. Zapisać rzeczywistą kompletność zamiast przedstawiać wyniki pilota jako pełną ewaluację.

Stan: rdzeń comp/suff jest wdrożony i sprawdzony na modelu analitycznym, małych adapterach i czterech istniejących BiLSTM. Wspólny evaluator zapisuje bazowe i perturbowane prawdopodobieństwa, współdzieli identyczne perturbacje i ogranicza batch. Runner IG/gradient × input/random/occlusion/LIME/SHAP/attention rollout z atomowym postępem, kontrolą pochodzenia i wznowieniem jest wdrożony: [instrukcja runnera](Etap3%20-%20runner%20eksperymentow.md). Warunkowe CI po przykładach i sparowane różnice z weryfikowanych zapisów są wdrożone: [bootstrap i porównania](Etap3%20-%20bootstrap%20i%20porownania.md). Notebook Colab i paczki dla wszystkich 12 wytrenowanych checkpointów są przygotowane: [ewaluacja XAI Colab](Etap3%20-%20ewaluacja%20XAI%20Colab.md). Macierz pierwszego przebiegu obejmuje 39 jobów na zbiór, z osobnym pilotem GPU i kontrolą wznowienia. Pełna ewaluacja pozostaje otwarta. Szczegóły: [metryki wierności](Etap3%20-%20metryki%20wiernosci.md).

**Odbiór diagnostyki B:** [porównanie metod](Etap3%20-%20porownanie%20metod%20BiLSTM%20B.md) obejmuje 1170 zapisanych rekordów na 90 wejściach val, 1080 wyjaśnień referencyjnych i importowane IG z dziewięcioma jawnymi brakami. Odtworzono 1800 kontrastów na wspólnych ID, przy zgodnych checkpointach, targetach i offsetach oraz osobnych seedach. To opisowe wyniki celowej próby val; nie zamykają warunków pełnej ewaluacji testowej.

**Odbiór na #3:** pierwsze krzywe comp/suff EN/PL z delete/mask, CI i czasami, podpisane n, model/run i seedami. W pełnym etapie kontynuujemy wszystkie wymagane replikacje.

- [x] Przygotować pierwsze figury badawcze SST-2 na wspólnych 250 ID, z osobnymi seedami, warunkowymi CI i ograniczeniami interpretacji czasu. [Figury i wnioski](Etap3%20-%20wykresy%20i%20wnioski%20SST2.md). Pozostałe zbiory nadal pozostają otwarte; wykres poprawności IG wykonano w P4.
- [x] Przygotować opisowe figury diagnostyczne BiLSTM B na wspólnych ID dostępnych dla IG, z osobnymi seedami, delete/mask i jawnym pokryciem. [23 figury, pakiet PDF i notatki](Etap3%20-%20figury%20i%20wnioski%20BiLSTM%20B.md) są odebrane; celowa próba val nie zastępuje pełnych eksperymentów testowych ani ich CI.

### P6. Prawdziwe porównanie w aplikacji

- [x] Udostępnić w eksploratorze trzy własne modele SST-2 i siedem metod XAI z poprawnymi etykietami, offsetami oraz interpretacją attention/random. [Integracja i weryfikacja](Etap3%20-%20integracja%20SST2%20w%20aplikacji.md). Pozostałe wyniki GPU są nadal oczekujące.

- [x] Rozszerzyć eksplorator na wszystkie 12 własnych Transformerów EN/PL, zweryfikować nazwy klas, seedy i osobne segmenty NLI. [Integracja modeli EN/PL](Etap3%20-%20integracja%20modeli%20EN%20PL.md). Oczekiwanie na pełne wyniki GPU pozostaje osobnym zadaniem.

**Pliki:** `api/main.py`, `api/registry.py`, `api/schemas.py`, `api/settings.py`, `configs/config.yaml`, `web/src/lib/api.ts`, `queries.ts`, `ExplorerPage.tsx`, `MethodComparisonPage.tsx`, `ResultsPage.tsx`, `ProgressPage.tsx`; `tests/test_api.py` i odpowiednie testy w `web/tests/`.

- [x] Podłączyć loadery i dispatch wdrożonych modeli i metod P2-P5. Odpowiedź wyjaśnienia zawiera target, run, parametry i pokrycie. Brakujące warianty embeddingów/A-B nadal wymagają wykonania P3.
- [ ] Dostępność sprawdzać dla konkretnego modelu i metody, nie tylko globalnej flagi rodziny. Dodać wybór wariantu embeddingu/A/B i runu, gdy istnieje.
- [x] Podmienić mocki porównania na prawdziwe heatmapy tego samego modelu/wejścia/targetu oraz comp/suff pojedynczego przykładu. Jawne budżety i stany oczekiwania/błędu są wdrożone. [Porównanie metod](Etap3%20-%20porownanie%20metod%20w%20aplikacji.md). Pełne runy pozostają offline; ich dashboard wymaga odebranych wyników.
- [x] Testować zmianę datasetu/modelu/tekstu/metod, usuwanie starego wyniku i zgodność kontekstu odpowiedzi. Odpowiedź z obcego runu lub targetu jest odrzucana; obcięty tekst ma osobne oznaczenie.
- [x] Po odbiorze integracji modeli ustawić odpowiednie flagi `live` i etap 2 -> done, etap 3 -> current. Pełny dashboard wierności oraz artefakty pozostają zablokowane do wdrożenia ich rzeczywistych danych.

**Odbiór:** demonstracja EN/PL na sentymencie i NLI, bez prezentowania danych przykładowych jako pomiarów.

## 6. Kolejność i punkty kontroli

1. **Fundament:** P0 i P1, mały test transformera P2, sprawdzenie gradientów BiLSTM i tokenizacji HerBERT-a. Odbiór: jedno wyjaśnienie end-to-end i rejestr runów.
2. **Modele i metody:** treningi P2, wdrożenie i pierwsze runy P3; P4 od random/occlusion i IG do LIME/SHAP/rollout. Odbiór: checkpointy wszystkich czterech transformerów, wdrożone warianty i kontrola RQ2.
3. **Pierwsze eksperymenty:** P4/P5, pilotaż czasu, porównywalne comp/suff EN/PL i kontynuacja replikacji. Odbiór: eksporty do raportu i lista oczekujących runów.
4. **Aplikacja i materiały:** P6, przykłady ilustracyjne, wykresy i prezentacja. Odbiór: macierz wykonanych runów i prawdziwe wyniki w UI.
5. **Zamrożenie prezentacji:** snapshot modeli, wyników, figur, źródeł i PDF; dalsze eksperymenty zapisujemy jako nowe runy.
6. **Próba i spotkanie:** test demo, kontrola PDF, demonstracja offline i próba mówienia. Następnie kontynuujemy pełne eksperymenty do oddania.

Tempo wynika z postępu i dostępności GPU. Pomiar kosztu na 10 zróżnicowanych przykładach poprzedza dużą serię. Wszystkie próbki, seedy, warianty i ablacje pozostają w zakresie; szybsza realizacja pozwala wcześniej przejść do następnego pakietu.

## 7. Materiały na spotkanie 3

Katalog docelowy: `report/prezentacje/spotkanie3/`. Materiały tworzymy po pojawieniu się rzeczywistych wyników. Proponowana liczba slajdów: 20-25, do dostosowania do czasu wystąpienia; nie ustalono długości prezentacji.

Odebrany moduł wyników B: [figury i notatki do omówienia](../report/prezentacje/spotkanie3/bilstm_b_wyniki.md), z trzystronicowym pakietem głównych figur i pełnym aneksem. To materiał do włączenia do docelowej prezentacji, z jawną diagnostyczną próbą val i ograniczeniami interpretacji.

- **Krótki powrót do punktu wyjścia:** 1-2 slajdy z rodzinami modeli i pytaniami RQ1-RQ4. Literatura ze spotkania 2 stanowi odniesienie, bez ponownego rozbudowanego przeglądu.
- **Modele i warianty:** DistilBERT/HerBERT, embeddingi i A/B; accuracy, macro-F1, wyniki klasowe, truncation oraz jawna liczba wykonanych seedów. Pierwsze porównania mają wspólne warunki i zaznaczone ograniczenia.
- **Jak powstaje wyjaśnienie:** jeden tekst EN i jeden PL, ten sam target, kilka metod; dla NLI osobno zaznaczone P/H. Przykłady z błędną predykcją również mogą być wartościowe, bo wyjaśniamy zachowanie modelu.
- **RQ2:** test liniowy, wykres błędu zupełności IG względem liczby kroków i own vs Captum. To główny dowód poprawności kodu.
- **RQ1/RQ4 - pierwsze wyniki:** krzywe comp/suff, delete vs mask, random i occlusion, CI i koszt. Bez gotowej tezy, że jeden język lub metoda jest ogólnie lepsza.
- **Ograniczenia i dalszy etap:** perturbacje OOD, różne modele/domeny/liczby klas EN/PL, koszt SHAP, pozostałe runy. M_H, podmiana przesłanki i e-SNLI jako następne analizy; wysoki M_H sam nie dowodzi ignorowania P.
- **Demo:** wybór EN/PL -> zadanie -> model/wariant -> metoda -> heatmapy i pierwsze comp/suff. Zapisany przebieg lub zrzuty tych samych wyników na wypadek problemów podczas pokazu.

Produkty: `spotkanie3.tex` i PDF, `Spotkanie3 - outline.md`, `Spotkanie3 - plan mówienia.md`, mapa kodu, `figures/` i manifest źródeł wyników. Nie tworzymy pięciu częściowo rozbieżnych wersji narracji; outline i notatki odpowiadają finalnej kolejności slajdów. Dokumentacja Markdown bez fizycznego zawijania akapitów.

Równolegle aktualizujemy `report/sections/metodologia.tex` i `wyniki.tex`, a po analizie `dyskusja.tex`. Liczby i figury pochodzą z eksportów runów, nie z ręcznej transkrypcji. Slajdy nie muszą zawierać dat organizacyjnych.

## 8. Ryzyka wymagające kontroli

- **Koszt pełnej macierzy:** wiele wariantów × seedy × metody × długości tekstów. Pomiar na 10 zróżnicowanych przykładach i rejestr runów przed dużym uruchomieniem; bez wymyślania liczby godzin.
- **Niespójna jednostka słowa:** mapowanie HerBERT/WordPiece, wystąpienia i n-gramy TF-IDF. Kontrole P1 są warunkiem interpretowania rankingów metod.
- **IG na BiLSTM:** brak gradientów przez wrapper predykcyjny, maski zależne od ID i zachowanie backendu LSTM. Osobny forward od embeddingów i test targetu na docelowym urządzeniu.
- **Maska i obcięcie:** różne semantyki maskowania i długości mogą zmienić ocenę. Raportować strategię, pokrycie i analizować tylko widziany tekst.
- **Pozorna replikacja:** trzy seedy wyjaśnienia nie zastępują trzech treningów. Metadane i podsumowania rozróżniają oba źródła zmienności.
- **Demo bez wyników:** usunięcie nakładki nie wystarczy. Odbiór sprawdza prawdziwe źródło heatmap i metryk dla każdego odblokowanego wariantu.

## 9. Odbiór przed prezentacją

- [ ] Testy właściwe dla każdego pakietu przechodzą; końcowo `uv run pytest` i konfiguracja lint projektu, bez deklarowania sukcesu na podstawie starych wyników.
- [ ] Frontend: `npm --prefix web test`, `npm --prefix web run lint`, `npm --prefix web run build` oraz sprawdzenie aplikacji na rzeczywistych przykładach.
- [ ] Model, metoda, target, run i próba są zgodne pomiędzy figurą, tabelą, API i slajdem.
- [ ] Jest wykres poprawności IG i pierwsze wyniki wierności EN/PL z random, dwiema strategiami i jawnym n.
- [ ] Są pierwsze porównania embeddingów/A-B; pełna macierz i status replikacji widoczne bez przemilczania braków.
- [ ] PDF kompiluje się i przeszedł kontrolę wizualną. Cytowania, podpisy i notatki odpowiadają faktycznie pokazanym wynikom.
- [ ] Snapshot i demo offline pozwalają odtworzyć prezentację bez ponownego treningu.

## 10. Pierwszy konkretny krok

Zacząć od P0 + P1 oraz małego P2: wersjonowane próbki, kontrakt słów i tensorowy forward BiLSTM/transformera. Odbiór pierwszego odcinka: po jednym tekście EN i PL przechodzi predykcję, IG, mapowanie na oryginalne słowa i prostą perturbację, z zapisanym targetem i metadanymi. Dopiero wtedy uruchamiać kosztowną serię eksperymentów. Pozwoli to sprawdzić wspólną infrastrukturę przed mnożeniem runów.
