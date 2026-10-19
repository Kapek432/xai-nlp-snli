# Rozszerzenie projektu o język polski — pełny zakres EN/PL

Data: 2026-10-19. Status: obowiązujący plan po korekcie użytkownika. Dane, TF-IDF, BiLSTM scratch i UI EN/PL są wdrożone; pełne eksperymenty XAI, ablacje, embeddingi i wariant B pozostają do wykonania. Rozszerzenie o polski nie zmniejsza pierwotnego zakresu.

## 1. Ustalenia i cel

Użytkownik potwierdził:

- Pełną ścieżkę polską: sentyment i NLI, te same rodziny modeli oraz metody XAI co dla angielskiego.
- Pełny dotychczasowy zakres także po dodaniu PL: wszystkie ablacje, pierwotne rozmiary prób i kilka seedów. Wcześniejszą zgodę na ograniczenia zastępuje obecna decyzja użytkownika.
- Oryginalne cztery klasy polskiego sentymentu.
- Spotkanie 2 za tydzień, następne co dwa tygodnie.

Daty robocze wynikające z tej informacji i daty rozmowy: **26.10.2026, 09.11.2026, 23.11.2026**. Są to daty wyliczone, nie terminy zweryfikowane w kalendarzu zajęć. Łącznie zostało pięć tygodni. Dostępność godzinowa zespołu pozostaje nieokreślona.

Proponowany tytuł: **„Wyjaśnialność modeli NLP dla języka angielskiego i polskiego: porównanie metod XAI oraz analiza artefaktów w NLI”**.

Celem jest zbadanie, czy obserwacje dotyczące wierności wyjaśnień i zależności od hipotezy powtarzają się w polskich zadaniach. To replikacja protokołu w innym środowisku językowym i danych, a nie eksperyment izolujący przyczynowy wpływ języka.

## 2. Punkt wyjścia w repozytorium

- Przygotowane dane EN: SST-2 i SNLI; źródło highlights e-SNLI jest rozpoznane.
- Działają TF-IDF + LR oraz BiLSTM scratch; dla SNLI także liniowy model tylko hipotezy.
- React + FastAPI mają eksplorator, wyniki i etapy. Wiele kolejnych widoków jest jeszcze zablokowanych.
- Rejestr backendu ładuje obecnie TF-IDF i BiLSTM. Transformer i większość metod XAI pozostają do realizacji.
- `report/sections/metodologia.tex` opisuje tylko angielski; `docs/decisions.md` zawiera historyczną decyzję „Polski poza zakresem”.
- Prezentacja #2 i raport mają istniejące wyniki EN. `results/presentation_snapshot.json` opisuje snapshot z 17.10 — nie jest automatycznie aktualnym potwierdzeniem stanu po przyszłych edycjach.

Wniosek: nie dokładamy języka do ukończonego pipeline'u XAI. Najpierw tworzymy wspólny pipeline, aby nie implementować go dwukrotnie.

## 3. Obowiązujący wariant: rozszerzenie bez cięcia zakresu

Użytkownik potwierdził dostępność czasu i realizację pełnego planu. Język polski dodaje zadania do istniejącej macierzy; nie zastępuje wcześniejszych eksperymentów i nie uzasadnia redukcji liczby przykładów, seedów, ablacji ani budżetu tuningu. Wcześniejszy wariant z mniejszymi próbami i ograniczonymi ablacjami jest wycofany.

Dotychczasowe prace z seedem 42 i próbami 200/50 są pilotażem. Ich manifesty, checkpointy i wyniki pozostają historycznie poprawne; pełna ewaluacja otrzyma osobne wersje prób i runów. Każda przyszła redukcja zakresu wymaga decyzji użytkownika.

## 4. Dane

### 4.1. Sentyment: PolEmo2.0-IN jako zbiór podstawowy

Źródło: [`allegro/klej-polemo2-in`](https://huggingface.co/datasets/allegro/klej-polemo2-in). Karta podaje podział train/validation/test: **5783/723/722**. Wariant IN dotyczy opinii z domen medycyny i hoteli; zachowujemy cztery klasy: pozytywna, negatywna, neutralna, ambiwalentna. Publikacja opisuje szerszy korpus niż wybrany wariant KLEJ [P2].

Dlaczego: polskie dane z ludzkimi etykietami, gotowe splity i istniejąca literatura porównująca m.in. BiLSTM oraz BERT. Pozwala powtórzyć rodziny modeli i ewaluację XAI.

Istotne ograniczenia i kontrola wejścia:

- To opinie, często wielozdaniowe, mimo nazwy pola `sentence`. Nie przenosimy limitu 64 tokenów z SST-2.
- Karta ma niespójności: opis wskazuje `text`, podgląd `sentence`; tabela rozkładu zamienia opisy plus/minus. Mapowanie tworzymy z rzeczywistych etykiet i kontrolujemy na przykładach oraz dokumentacji źródłowej.
- Nagłówek karty wskazuje CC-BY-SA-4.0, jej sekcja License — CC-BY-NC-SA-4.0. Zapisujemy obie informacje i weryfikujemy licencję konkretnej dystrybucji u źródła przed dalszą redystrybucją danych.

**PolEmo2.0-OUT**: opcjonalny test przesunięcia domeny po wykonaniu zakresu podstawowego. Warianty IN i OUT współdzielą trening; nie traktujemy ich jako niezależnych korpusów treningowych. Nie dodajemy OUT do obowiązkowego harmonogramu.

### 4.2. NLI: CDSC-E jako zbiór podstawowy

Źródło: [`allegro/klej-cdsc-e`](https://huggingface.co/datasets/allegro/klej-cdsc-e). Podział **8000/1000/1000**, trzy klasy NLI, polskie pary opisów obrazów. Karta podaje CC-BY-NC-SA-4.0 [P1, P3].

Dlaczego: rodzimy polski zasób, podobny rodzaj tekstów do SNLI i bezpośrednie zastosowanie diagnostyki pary vs hipoteza. Nie jest tłumaczeniem SNLI.

**Dwa warunki przed treningiem:**

1. Sprawdzić kierunek wynikania. Artykuł [P3, s. 788; piąta strona PDF] definiuje relację jako „b entails a”, a karta ma także sprzeczny przykład. Nie zakładamy automatycznie `sentence_A = premise`. Audytujemy minimum 20 jednoznacznych przykładów wynikania i format źródłowy, dokumentujemy mapowanie P/H, następnie zamrażamy adapter i testy regresji. Jeżeli rozbieżność pozostaje nierozstrzygnięta, kontakt ze źródłem lub wybór SICK_PL przed jakimkolwiek treningiem.
2. Uwzględnić niezbalansowanie. Według karty około 74% testu stanowi neutralność. Dodajemy baseline większościowy, macro-F1, wyniki klasowe i confusion matrix; accuracy nie jest samodzielnym dowodem dobrej jakości ani artefaktów.

### 4.3. Alternatywy, bez rozszerzania obowiązkowej macierzy

- **[SICK_PL](https://huggingface.co/datasets/sdadas/sick_pl)**: ręczne tłumaczenie SICK, splity 4439/495/4906; karta podaje CC-BY-NC-SA-3.0. Alternatywa dla CDSC-E, opisana w [P5]. Para oryginalny SICK + SICK_PL może kiedyś dać lepszą kontrolę treści EN–PL, ale wymaga wspólnego protokołu i zgodności identyfikatorów; to dodatkowy eksperyment.
- **[LingFeatured NLI](https://doi.org/10.1017/S1351324923000220)**: 2432 pary skupione na faktywności; interesujący test diagnostyczny [P6], zbyt wyspecjalizowany jako główny odpowiednik SNLI w tym projekcie.
- Automatycznie tłumaczone SNLI/e-SNLI nie wchodzi do podstawy: tłumaczenie może zmieniać relację NLI i wprowadzać artefakty. Projekcja highlights nie tworzy niezależnego ludzkiego gold standardu PL.

### 4.4. Wspólny protokół przygotowania

- Jawne `dataset_id`, `task_type`, `language`, `label_schema`, rewizja źródła, licencja, ID przykładu, fingerprint i wersja preprocessingu.
- Zachowanie oficjalnych splitów; audyt duplikatów par, powtarzających się zdań i powiązań źródłowych, o ile metadane są dostępne. Powtórzenie pojedynczego zdania w różnych parach raportujemy oddzielnie od identycznej pary.
- Jeśli audyt ujawni przeciek, publikujemy wersjonowany protokół naprawy i odróżniamy wynik od oficjalnego benchmarku. Nie przenosimy przykładów między splitami bez zapisania tej zmiany.
- Statystyki długości, klas, obcięcia i liczby podsłów na słowo. Przegląd minimum 20 przykładów na dataset, w tym wszystkich klas.
- Słownik BiLSTM i TF-IDF dopasowane wyłącznie do train; tuning i decyzje o limitach na train/val.
- Oryginalny tekst PL i polskie znaki pozostają zachowane; nie dodajemy lematyzacji jako domyślnego preprocessingu.

## 5. Modele i macierz metod

Dla każdego z czterech datasetów: **TF-IDF + LR, BiLSTM scratch, transformer**. Dodatkowo TF-IDF tylko hipotezy dla obu datasetów NLI. Daje to **12 modeli głównych + 2 diagnostyczne** na ziarno przed dodaniem obowiązkowych wariantów embeddingów i architektury B; ta liczba nie jest limitem pełnej macierzy. Dotychczasowe pięć checkpointów EN można zachować jako istniejące przebiegi, po kontroli zgodności protokołu.

- EN: planowany DistilBERT, osobny fine-tuning na SST-2 i SNLI.
- PL: rekomendowany **[HerBERT-base-cased](https://huggingface.co/allegro/herbert-base-cased)** [P4], osobny fine-tuning na PolEmo i CDSC-E. To bazowy model językowy, nie gotowy klasyfikator obu zadań.
- „Ta sama rodzina” oznacza porównywalną rolę w eksperymencie. HerBERT i DistilBERT różnią się architekturą, rozmiarem oraz pretreningiem. Różnica wyników nie identyfikuje wpływu języka.
- Wspólny XLM-R-base dla EN i PL [P7] byłby lepszą kontrolą architektury, lecz wymaga dodatkowych treningów. Pozostaje wariantem dodatkowym, nie zastępuje obowiązkowego zakresu.

Zastosowanie metod:

- TF-IDF: dokładne atrybucje liniowe, LIME, SHAP, occlusion, random. Atrybucja cech/n-gramów i atrybucja wystąpień słów muszą mieć jawnie określoną relację.
- BiLSTM: IG własne i Captum, LIME, SHAP, gradient × input, occlusion, random.
- Transformer: jak BiLSTM oraz attention rollout.
- Attention rollout nie dotyczy modeli bez mechanizmu attention; nie wymagamy sztucznej pełnej macierzy.

Pełny zakres metod nie oznacza pełnej liczby kosztownych prób. IG własne vs Captum jest kontrolą implementacji; nie musimy podwajać całej ewaluacji produkcyjnej.

## 6. Pytania badawcze i ewaluacja

RQ1–RQ3 pozostają. Rozszerzamy ich opis o język i dataset. Dodajemy **RQ4: „Czy rankingi wierności metod XAI i diagnostyka zależności od hipotezy powtarzają się w polskich zadaniach, przy uwzględnieniu różnic zbiorów i modeli?”**.

### Budżet i uczciwe porównanie

- Pełny oficjalny test do oceny jakości modeli; do strojenia wyłącznie walidacja.
- Pełny `test_explain`: **min(1000, liczba przykładów testowych)** na dataset: SST-2 872, SNLI 1000, PolEmo 722, CDSC-E 1000. Stratyfikacja i zapisane ID; SNLI-1000 zachowujemy. Wszystkie dostępne metody porównujemy na tej samej próbie w danym wariancie ewaluacji. Nie zwiększamy liczebności przez duplikowanie przykładów.
- Pełny `test_explain_slow`: **250 przykładów/dataset**, zagnieżdżony w pełnym `test_explain`, zgodnie z pierwotnym budżetem wolnych metod EN. Wszystkie metody porównujemy także na wspólnej próbie 250. Istniejące PL 200/50 zachowujemy jako pilotaż; nowe próbki przygotujemy w osobnym katalogu, z nowymi hashami, bez nadpisania manifestów dawnych treningów.
- Wszystkie klasy zachowane; zapisujemy rzeczywiste liczebności i przedziały ufności per klasa. Zwiększenie próby nie usuwa niezbalansowania CDSC-E.
- Główna ocena XAI obejmuje wszystkie wylosowane przykłady; rozbicie poprawne/błędne jest dodatkowe. Stała klasa docelowa to predykcja na niezmienionym wejściu.
- Comprehensiveness/sufficiency dla k = 1, 5, 10, 20, 50% słów; delete i mask jako obowiązkowa kontrola protokołu. Maskowanie jest właściwe dla danego modelu i jawnie opisane; nie traktujemy znacznika OOV w LR jak natywnego tokenu maski transformera.
- Bootstrap 95% CI (1000 resampli) i sparowane różnice metod na wspólnych przykładach. Przy zależnych parach rozważamy resampling grup źródłowych, jeśli są znane. Bootstrap po przykładach nie mierzy niepewności treningu.
- **Trzy seedy treningów: 42/43/44**, dla pełnej zaplanowanej macierzy modeli i wariantów EN/PL przy konfiguracji ustalonej na walidacji. Pełna ewaluacja XAI i ablacji na każdym checkpointcie, a nie tylko replikacja wybranego kontrastu. Dla każdej metody losowej trzy niezależne seedy **101/102/103** na checkpoint; metody deterministyczne nie są sztucznie powtarzane na tym samym modelu. Oddzielnie raportujemy zmienność treningu i metody; powtórzenia tego samego przykładu nie są niezależnymi obserwacjami w bootstrapie.
- Pilotaż czasów na 10 przykładach o różnych długościach przed pełnym uruchomieniem. Zapis czasu, sprzętu, wywołań modelu, parametrów metody i truncation.

### Polski i jednostka wyjaśnienia

- Agregacja do słów przez identyfikatory słów/offsety oryginalnego tekstu i segmenty, bez heurystyki samego `##`. HerBERT stosuje BPE [karta modelu]; obecne `common/words.py` zakłada WordPiece.
- Ustalenie jednej definicji słowa do perturbacji i k%; test polskich znaków, interpunkcji, powtórzeń, granic P/H i tokenów specjalnych.
- Domyślna agregacja sum; pełna ablacja agregacji (sum/mean/max), baseline IG, skali logit/probability oraz liczby kroków IG. Siatkę i wartości zamrażamy na walidacji przed testem, obejmując także kombinacje czynników tam, gdzie mają zastosowanie. Wyjaśnienie i ewaluacja dotyczą wyłącznie tekstu faktycznie widzianego przez model. Kontrole zupełności i zgodności z Captum nie zastępują tabel ablacji.
- Dla długich opinii limit wejścia dobieramy na train/val; plan początkowy 256 tokenów, kontrola do 512 po pomiarze pamięci i pokrycia. UI wskazuje fragment obcięty i procent tokenów poza wejściem. Zmiana limitu jest częścią wersji eksperymentu.

### Artefakty NLI

- Para vs hipoteza, baseline większościowy, wyniki klasowe, udział masy atrybucji M_H i ważność na słowo.
- Podmiana przesłanki z zachowaniem hipotezy, kilka losowań na przykład, raport zmiany prawdopodobieństwa i klasy, osobno według oryginalnej etykiety i długości segmentów.
- Losowa nowa para nie ma automatycznie znanej etykiety; brak zmiany predykcji nie zawsze oznacza błąd. Do twierdzeń o semantycznej poprawności interwencji potrzebne są zweryfikowane kontrprzykłady.
- Testujemy istnienie artefaktów CDSC-E; nie zakładamy, że są takie same jak w SNLI.
- e-SNLI agreement zostaje dodatkiem EN. W przejrzanych źródłach nie potwierdzono równoważnego zestawu polskich tokenowych rationales dla wybranych danych. PL pokazuje „brak adnotacji”, nie zero punktów. Własna anotacja dwóch osób byłaby osobnym pilotażem, nie obowiązkowym benchmarkiem.

## 7. Integracja w kodzie, API i UI

### Model danych i zgodność istniejących runów

Docelowo rozdzielamy `task_type: sentiment | nli`, `language: en | pl`, `dataset_id` i `label_schema`. Nie dokładamy warunków „jeśli nie SST-2, to NLI”.

Kolejność migracji:

1. Nowy wspólny opis datasetu, np. `common/tasks.py`, oraz adaptery `data_io/polemo2.py`, `data_io/cdsc_e.py`.
2. `configs/config.yaml`: rejestr datasetów, modeli, etykiet, budżetów i etapów PL. W okresie przejściowym `task` zachowuje dawne ID datasetu; nowy `task_type` określa semantykę wejścia.
3. `baselines/tfidf_lr.py`, `neural/training.py`, `neural/bilstm.py` oraz skrypty prepare/train/tune: tryby text/pair/hypothesis zamiast nazw benchmarków. Cztery klasy PolEmo z metadanych. Loader dawnych checkpointów mapuje stare tryby bez ich przepisywania.
4. `common/runs.py`: jawne pola języka/datasetu/modelu/seed/rewizji; legacy adapter dla starych CSV. Koniec wyprowadzania metadanych przez `model_name.split('_')[0]` i domyślnego przypisywania rodzin na podstawie nazwy.
5. Nowe checkpointy i wyniki w osobnych przestrzeniach datasetu i runu. Trening PL nie nadpisuje modeli, tuningu, metryk ani przykładów EN. Klucze cache uwzględniają model/run, wejście, metodę i jej parametry.
6. Wspólny wrapper transformera i rejestr loaderów; obsługa różnic tokenów specjalnych, segmentów, embeddings i dostępności attention. Test wydobycia attention dla konkretnego backendu przed rollout.

### Backend

Zmiany w `api/settings.py`, `api/schemas.py`, `api/registry.py`, `api/main.py`:

- Lista datasetów z językiem, typem zadania, etykietami i obsługą rationales.
- Modele i metryki zwracają jawne metadane; istniejące endpointy i identyfikatory modeli EN pozostają obsługiwane.
- Walidacja `text` vs `(premise, hypothesis)` na podstawie `task_type`.
- Dostępność modelu/metody i status eksperymentów dla konkretnego datasetu. Samo globalne `method_ig = live` nie wystarcza do ogłoszenia gotowości całego PL.
- Odpowiedź wyjaśnienia zawiera docelową klasę, offsety, segmenty, informację o truncation oraz identyfikator runu.

### Frontend

Zmiany w `web/src/lib/api.ts`, `queries.ts`, `ExplorerPage.tsx`, `TextInputs.tsx`, `ResultsPage.tsx`, `ArtifactsPage.tsx`, `FaithfulnessPage.tsx`, `EsnliPage.tsx`, `ProgressPage.tsx`:

- Wybór **język → zadanie → dataset → model → metoda**; etykiety interfejsu pozostają polskie. Język danych i język interfejsu to osobne rzeczy.
- Zmiana datasetu czyści stare wejście, predykcję i niezgodne wybory; wyniki spóźnionego requestu nie trafiają do nowego kontekstu.
- Przykłady PL, cztery prawdopodobieństwa PolEmo, polskie nazwy etykiet przy zachowanych kanonicznych ID.
- Filtry datasetu, runu i seedu w wynikach/wierności. Bez wspólnego słupka accuracy sugerującego równoważność SST-2 i PolEmo.
- „Artefakty NLI” zamiast „Artefakty SNLI”, wybór SNLI/CDSC-E i widoczne proporcje klas.
- Widok agreement dostępny dla e-SNLI EN; dla PL czytelna informacja o braku adnotacji. Stan `not_applicable` odróżniony od `locked` i błędu.
- Podświetlenia polskich znaków przez istniejący kontrakt offsetów Unicode; suma podsłów i tokeny specjalne sprawdzone w backendzie. Osobne testy dla powtórzeń i znaków spoza BMP, bo frontend operuje na UTF-16.
- Postęp osobno EN/PL; dane demonstracyjne nadal wyraźnie opisane. Funkcja jest `live` dopiero po rzeczywistym wdrożeniu.

## Korekta zakresu: embeddingi i bi-encoder B

Na wyraźne polecenie użytkownika z 19.10.2026 nie usuwamy porównania embeddingów ani bi-encodera B. Są obowiązkowe obok pełnej ścieżki PL. Zastępuje to wcześniejszą propozycję ograniczenia tych elementów.

- Embeddingi: scratch vs GloVe i fastText dla EN; scratch vs fastText dla PL. Nie zakładamy dostępności polskiego odpowiednika GloVe. Dokumentujemy źródło, wersję, licencję, wymiar, pokrycie słownika/OOV i aktualizowanie wag; stan obecny to wyłącznie scratch.
- NLI: A = jedna sekwencja premise + SEP + hypothesis; B = osobne kodowanie zdań. Porównanie A/B wykonujemy dla SNLI i CDSC-E przy ustalonej konfiguracji embeddingów. Wszystkie zadeklarowane porównania pozostają obowiązkowe; dokładną macierz zamrażamy przed testami.
- Embeddingi porównujemy przy ustalonej architekturze A dla NLI; potem A/B przy tym samym embeddingu i protokole. Zachowujemy splity, seedy, budżet i selekcję wyłącznie na walidacji. Ewentualne różnice wymiaru/parametrów raportujemy jako ograniczenie porównania.
- Każdy wariant otrzyma własny model ID, checkpoint, manifest i wiersze metryk; UI pokaże architekturę i embedding, a stan dostępności wynika z rzeczywistych artefaktów. Obecnych wyników scratch A nie zmieniamy w wyniki pozostałych wariantów.
- Kryterium ukończenia: rzeczywiste treningi, accuracy/macro-F1, pokrycie/OOV i koszt, porównanie wyjaśnień w odpowiednich metodach XAI, tabele i dyskusja w raporcie. Kod, checkpointy i wyniki GloVe/fastText/B są jeszcze do wykonania.

## 8. Harmonogram do 23.11

### 19–25.10: S1-PL — fundament i aktualizacja #2

- Audyt formatów, licencji, etykiet i kierunku CDSC-E; zamrożone splity i statystyki długości.
- Minimalna migracja metadanych, polskie adaptery i TF-IDF: PolEmo, CDSC para, CDSC hipoteza.
- Test zgodności starego EN; UI pozwala wybrać polskie dane i działające baseline'y.
- BiLSTM PL po baseline'ach: trening na Colab, bez szerokiego gridu. Jest celem tygodnia, ale nie blokuje prezentacji.
- Spójny update slajdów, harmonogramu i raportu opisujący faktyczny stan. Zamrożenie demo najpóźniej 25.10.

**26.10 — spotkanie 2:** wyniki EN + uzasadnienie rozszerzenia + zweryfikowane polskie dane; baseline PL/demo, jeśli trening przeszedł kontrolę. BiLSTM PL i XAI pokazujemy jako zrealizowane wyłącznie, jeśli istnieją wyniki. Wyraźnie: fundament EN ukończony, fundament PL ma własny status.

### 27.10–01.11: S2 — modele obu języków

- BiLSTM scratch A EN/PL jest gotowy. Kolejny obowiązkowy zakres: porównanie scratch/GloVe/fastText (GloVe EN; fastText EN/PL) oraz bi-encoder B dla SNLI i CDSC-E.
- Fine-tuning dwóch DistilBERT EN i dwóch HerBERT PL.
- Tuning z porównywalnym budżetem EN/PL; zachowujemy wcześniejszy zakres poszukiwania, w tym grid BiLSTM. Polski nie stanowi powodu zmniejszenia liczby konfiguracji. Early stopping i wybór wyłącznie na walidacji.
- Obsługa BPE i offsetów, wrapper transformera, testy attention, IG własne vs Captum na małej próbie.
- Pierwsze pomiary pamięci i czasów XAI; decyzja o budżetach oparta na walidacji/pilotażu, nie na wyniku testowym.

### 02–08.11: S3 — XAI i pierwsza ewaluacja

- IG, LIME, SHAP, rollout oraz punkty odniesienia w odpowiednich rodzinach modeli.
- Testy poprawności RQ2, delete/mask, pełne wersjonowane próbki do 1000/250 i kilka seedów i wstępne comp/suff.
- Porównanie metod w UI, eksport wyniku z metadanymi; smoke test obu języków i obu zadań.

**09.11 — spotkanie 3:** wszystkie rodziny modeli EN/PL, pierwsze porównania embeddingów i A/B, działające metody, wyniki poprawności i pierwsza wierność. Jeśli koszt pełnego SHAP jest zbyt wysoki, pokazujemy kontrolowaną próbkę z podanym n i czasem.

### 10–15.11: S4 — eksperymenty i artefakty

- Pełne porównania scratch/GloVe/fastText oraz NLI A/B dla EN/PL; zamrożone runy, pozostałe seedy, bootstrap i sparowane porównania, pomiary kosztu.
- Diagnostyka SNLI/CDSC-E: hyp-only, M_H, podmiana przesłanki, analiza klasowa.
- Uzupełnianie wyników i dyskusji w LaTeX równolegle z analizą, nie dopiero w ostatnim tygodniu.

### 16–22.11: S5 — synteza i oddanie

- Pełne ablacje: agregacja, baseline IG, logit vs probability i liczba kroków IG, wraz z kombinacjami w zadeklarowanej siatce i powtórzeniami na kilku seedach; e-SNLI EN na ustalonej próbie.
- Wnioski RQ1–RQ4, ograniczenia porównań EN/PL, końcowe wykresy/UI.
- Kompilacja i wizualna kontrola PDF raportu, harmonogramu i slajdów; reprodukcja małego przebiegu.
- Zamrożenie wyników do 19.11; 20–22.11 na poprawki, demo i próbę prezentacji.

**23.11 — spotkanie 4:** kod, raport, prezentacja, demo EN/PL i opis odtwarzania wyników.

### Alternatywy, które nie były obowiązkowym zakresem

- Dodatkowe BERT-large, PLLuM, modele generatywne i wspólne XLM-R jako kolejna oś eksperymentu.
- Żadna z czterech pierwotnych osi ablacji nie jest wyłączona. Pełna siatka obowiązuje w rodzinach modeli i metodach, w których czynniki mają zastosowanie.
- PolEmo-OUT, SICK/SICK_PL jako dodatkowy korpus i własny benchmark rationales PL.

Dotychczasowy szacunek 35–60 roboczogodzin dotyczył samego dołożenia PL, nie pełnej macierzy. Po korekcie użytkownika nie używamy tego szacunku jako podstawy cięcia zakresu. Terminy spotkań pozostają bez zmian; pomiary czasu służą planowaniu i raportowaniu kosztów. Jeśli pojawi się problem wykonawczy, zgłaszamy go użytkownikowi zamiast samodzielnie zmniejszać zakres.

## 9. Jak zmieniamy prezentację na spotkanie 2

Główne źródło: `report/prezentacje/spotkanie2/spotkanie2.tex`.

Nie dokładamy kilkunastu slajdów do już obszernej prezentacji. Dodajemy trzy zasadnicze slajdy i aktualizujemy istniejące:

1. **Cel/tytuł/RQ:** nowy tytuł EN/PL; RQ4 oraz rozdzielenie obecnych wyników EN od rozszerzenia PL.
2. **Nowy: „Dlaczego polski?”** Replikacja protokołu, odmiana i segmentacja podsłów, brak założenia przenoszalności rankingu XAI. Język jest jedną z różnic, a nie izolowaną przyczyną.
3. **Nowy: „Polskie dane i modele”** PolEmo-IN: cztery klasy, 5783/723/722; CDSC-E: trzy klasy, 8000/1000/1000; TF-IDF, BiLSTM, HerBERT. Uwaga o kierunku CDSC i majority baseline.
4. **Nowy: „Stan PL na dziś i najbliższe kroki”** Tylko rzeczywiście wykonane zadania, dostępne run_id i ewentualne wyniki. Brak wyników oznaczamy jako plan, bez liczb przykładowych przypominających pomiar.
5. **Istniejący slajd aplikacji:** filtry języka/datasetu i prawdziwy screen PL po wdrożeniu; jeśli brak wdrożenia, opis planu bez udawanego ekranu gotowej funkcji.
6. **Istniejący plan kolejnego etapu:** daty 09.11 i 23.11, oba języki, obowiązkowe porównanie embeddingów i bi-encoder B obok pełnej ścieżki PL.

Dotychczasowe wyniki EN zachowują oznaczenia datasetu i runu. Budżet dodatkowej narracji: około 2–3 minuty; przy limicie wystąpienia skracamy szczegóły tuningu/przeglądu metod, przenosząc je do zapasu.

Aktualizujemy także `docs/Spotkanie2 - outline.md`, `docs/Spotkanie2 - plan mówienia.md`, `docs/Spotkanie2 - prezentacja zarys.md`, `docs/Synteza - spotkanie 2.md` i README prezentacji. TeX jest źródłem kolejności slajdów; notatki dopasowujemy do finalnej wersji.

Po kompilacji odświeżamy snapshot prezentacji z nowym czasem i hashami, zachowując pochodzenie liczb EN. Sam update slajdów nie wymaga ponownego treningu EN. Historyczny snapshot archiwizujemy zamiast nadpisywać jego datę.

## 10. Aktualizacja LaTeX i pozostałej dokumentacji

- `docs/Plan realizacji.md`: wersja 4.0, nowy zakres, terminy i zadania S1-PL–S5; wspólna kolejka dla dwóch osób nadal obowiązuje.
- `docs/Harmonogram.tex`: tytuł EN/PL, dane i modele, RQ4, zadania PL w istniejących pięciu etapach, konkretne daty spotkań. Etap 2 nie jest w całości zamknięty dla nowo dodanego PL.
- `docs/Harmonogram - wyjaśnienia.md`: opis BPE/offsetów, czterech klas PolEmo, niezbalansowania CDSC i ograniczeń wnioskowania o języku.
- `docs/decisions.md`: nowy wpis z 19.10 zastępujący decyzję „Polski poza zakresem”; pozostawienie historii i wskazanie nowej decyzji. Osobne wpisy o czterech klasach, HerBERT, budżecie i pełnym zakresie ablacji.
- `README.md`: zakres EN/PL, przygotowanie datasetów, wybór konfiguracji, odtwarzanie nowych runów. Instrukcje uruchomienia skryptów dodajemy po implementacji ich rzeczywistej składni.
- `report/main.tex`: nowy tytuł, bez deklarowania gotowych wyników PL.
- `report/sections/wstep.tex`: motywacja polskiego rozszerzenia i charakter replikacji.
- `report/sections/stan_wiedzy.tex`: polskie benchmarki, modele i różnice zasobów XAI z cytowaniami [P1–P4]; materiały opcjonalne wyraźnie oddzielone.
- `report/sections/cel_zakres.tex`: cel, RQ4, oba języki, oryginalne cztery klasy, wyłączenie generowania wyjaśnień tekstowych z podstawy.
- `report/sections/metodologia.tex`: źródła i rewizje danych, splity, label mapping, kierunek CDSC, modele, długości wejścia, agregacja, próbki, seedy, koszty i jawna obsługa e-SNLI tylko EN.
- `report/sections/wyniki.tex`: osobne sekcje datasetów; jakość modeli, wierność, artefakty i koszty. Nowe wartości wyłącznie z zapisanych runów. Porównania EN/PL odnoszą się do trendów/rankingów, nie do prostego odejmowania accuracy między różnymi zadaniami.
- `report/sections/dyskusja.tex`: confounding model/domena/język/liczba klas, rozmiary danych, małe próbki klas, truncation, perturbacje OOD i dostępność rationales.
- `report/sections/wnioski.tex`: odpowiedzi na RQ1–RQ4 po analizie; brak gotowej tezy „polski jest trudniejszy”.
- `report/literatura.bib`: zweryfikowane metadane [P1–P4]; [P5–P7] gdy rzeczywiście omawiamy alternatywy. Notatki w `report/notes/` według istniejącego szablonu.
- `report/citation_evidence_audit.md`: dowody dla nowych twierdzeń; pełnotekstowa weryfikacja przed przeniesieniem szczegółowych tez do raportu. Poniższa lista jest selekcją źródeł, nie kompletnym audytem cytowań.

Kompilujemy istniejące projekty raportu, harmonogramu i Beamera oddzielnie; kontrolujemy niezdefiniowane cytowania, odsyłacze, przepełnienia i wygląd stron. Kompilacja PDF sama nie potwierdza poprawności treści ani aktualności wyników.

## 11. Literatura i przeznaczenie źródeł

Źródła sprawdzone online 19.10.2026; szczegóły dystrybucji ponownie weryfikujemy przy pobieraniu i przypinamy rewizję.

- **[P1] Rybak, Mroczkowski, Tracz, Gawlik (2020), [KLEJ: Comprehensive Benchmark for Polish Language Understanding](https://aclanthology.org/2020.acl-main.111/), ACL, 1191–1201.** Kontekst doboru benchmarków i ewaluacji polskich modeli. Rdzeń przeglądu.
- **[P2] Kocoń, Miłkowski, Zaśko-Zielińska (2019), [Multi-Level Sentiment Analysis of PolEmo 2.0: Extended Corpus of Multi-Domain Consumer Reviews](https://aclanthology.org/K19-1092/), CoNLL, 980–991.** Pochodzenie i sposób anotacji sentymentu. Rdzeń sekcji danych.
- **[P3] Wróblewska, Krasnowska-Kieraś (2017), [Polish evaluation dataset for compositional distributional semantics models](https://aclanthology.org/P17-1073/), ACL, 784–792.** Konstrukcja CDSCorpus i semantyka relacji. Rdzeń; definicję kierunku sprawdzono w pełnym tekście na s. 788.
- **[P4] Mroczkowski, Rybak, Wróblewska, Gawlik (2021), [HerBERT: Efficiently Pretrained Transformer-based Language Model for Polish](https://aclanthology.org/2021.bsnlp-1.1/), BSNLP, 1–10.** Uzasadnienie transformera PL, jego pretreningu i zakresu porównania. Rdzeń sekcji modeli.
- **[P5] Dadas, Perełkiewicz, Poświata (2020), [Evaluation of Sentence Representations in Polish](https://aclanthology.org/2020.lrec-1.207/), LREC.** Kontekst SICK_PL i alternatywnych reprezentacji. Do krótkiej dyskusji wyboru danych.
- **[P6] Ziembicki, Seweryn, Wróblewska, [Polish natural language inference and factivity: An expert-based dataset and benchmarks](https://doi.org/10.1017/S1351324923000220), Natural Language Engineering 30, 385–416.** Online 2023, numer czasopisma 2024 — nie mylić z preprintem 2022. Opcjonalne tło dla polskiego NLI.
- **[P7] Conneau i in. (2020), [Unsupervised Cross-lingual Representation Learning at Scale](https://aclanthology.org/2020.acl-main.747/), ACL.** Źródło XLM-R dla ewentualnego przyszłego eksperymentu ze wspólnym modelem.

Obecna literatura XAI pozostaje podstawą: IG, LIME, SHAP, attention rollout, ERASER i hypothesis-only. Nowa literatura uzasadnia dane i modele PL; nie zastępuje definicji metod ani nie dowodzi ich wierności na polskim.

## 12. Kolejność wdrożenia i kryteria odbioru

1. **Dane i metadane:** adaptery PL + jawne zadanie/język/dataset; audyt etykiet, kierunku, splitów i licencji. Odbiór: statystyki, wersje, test mapowań, brak niejawnego nadpisywania EN.
2. **Modele bazowe i UI PL:** trening TF-IDF i BiLSTM, rejestr i polskie przykłady. Odbiór: poprawne wejścia text/pair, cztery klasy sentymentu, wyniki z run_id, zgodność dawnych checkpointów.
3. **Materiały #2:** zakres, harmonogram, bibliografia, slajdy i notatki opisują ten sam stan; PDF kompilują się i są sprawdzone wizualnie.
4. **Transformery i tokeny:** dwa EN i dwa PL, wspólny adapter XAI. Odbiór: zgodne prawdopodobieństwa, etykiety, mapowanie podsłów, granice segmentów i jawne obcięcie.
5. **Metody i wierność:** test liniowy, zupełność IG, zgodność z Captum, deterministyczne próby i zapisy metryk. Odbiór: działająca macierz właściwa dla rodzin, wspólne ID do porównań i brak fikcyjnych wyników w UI.
6. **Artefakty i synteza:** wyniki SNLI/CDSC-E z kontrolą klas i długości; raport odpowiada na RQ4 z ograniczeniami. Odbiór: odtwarzalny mały run, eksporty, końcowe PDF i demo obu języków.

Weryfikacja wdrożenia: testy danych i mapowań, regresja starego API/checkpointów, test offsetów PL/BPE, smoke test 2 języków × 2 zadań, testy metod XAI; istniejące `pytest`, build/lint UI oraz kompilacja i przegląd PDF. W fazie przygotowania tego planu nie uruchamiano treningów ani tych testów, ponieważ kod nie był zmieniany.
