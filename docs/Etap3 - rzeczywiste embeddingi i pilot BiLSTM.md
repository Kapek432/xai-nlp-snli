# Etap 3 - rzeczywiste embeddingi i pilot BiLSTM

## Zakres

Pobrano GloVe 6B 300d EN oraz fastText Common Crawl/Wikipedia 300d EN i PL. Serwer Stanford był niedostępny, dlatego GloVe pobrano z [oficjalnego repozytorium Stanford na Hugging Face](https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip), wskazanego przez [autorów GloVe](https://github.com/stanfordnlp/GloVe). fastText pochodzi z [zasobów autorów](https://fasttext.cc/docs/en/crawl-vectors.html). Źródła, wersje i licencje opisano także w instrukcji runnera. Samodzielnie obliczone SHA-256 wiążą eksperyment z odebranymi bajtami; nie są niezależnym podpisem wydawcy.

Archiwa przechowujemy w `data/large/embeddings/downloads/`, a zwarte słowniki w `data/large/embeddings/compact/`. Duże pliki są wyłączone z Git. Nie rozpakowywano nieużywanych wymiarów GloVe i nie zapisano pełnych wielogigabajtowych tekstów fastText obok archiwów. Pliki źródłowe są czytane strumieniowo do końca, z kontrolą CRC ZIP / trailerów gzip, wymiarów, liczebności fastText i skończoności wszystkich wektorów, również niewykorzystanych.

Skrypt `scripts/prepare_pretrained_embeddings.py` buduje unię słowników train o `min_freq=2`: SST-2/SNLI dla EN oraz PolEmo2/CDSC-E dla PL. Zachowuje dokładnie pasujące wektory, bez uczenia nowych wektorów, normalizacji lub generowania subwordów. Test nie jest odczytywany. Wszystkie słowa dopuszczone do kompaktowego pliku pochodzą z train; słowa walidacyjne nie poszerzają tej listy. Model korzysta nadal tylko z własnego słownika, więc obecność słowa z train drugiego zadania nie dodaje go do słownika pierwszego modelu.

Raporty `results/glove_en_300_preparation.json`, `results/fasttext_en_300_preparation.json` i `results/fasttext_pl_300_preparation.json` zawierają hashe archiwów i pełnego rozpakowanego tekstu, hash zwartego pliku, pochodzenie, liczebności, fingerprinty danych i implementacji oraz pokrycie. Zwarte pliki zachowują oryginalne wiersze wektorów. Wersja w manifeście ma jawny sufiks `train-vocab-union-v1`; to filtrowany zasób, a nie pełny słownik źródłowy. Manifesty właściwe do użycia przez runner znajdują się w `results/large/embedding_sources/`; ich konkretne ścieżki zapisano w polu `source_manifest` raportów.

## Pokrycie

Typy to zwykłe słowa własnego słownika train, bez PAD/UNK/SEP. Pokrycie wystąpień liczymy przed truncation. Token ma wektor pretrained tylko wtedy, gdy występuje we własnym słowniku modelu i w odpowiednim źródle. Słowa val-only i słowa odrzucone przez `min_freq` trafiają do UNK, nawet jeśli istnieją w pełnym fastText/GloVe. Raport osobno pokazuje liczbę tokenów UNK, dzięki czemu nie utożsamiamy OOV modelu z brakującymi wektorami źródła. Nie jest to pomiar jakości klasyfikacji ani pokrycie wyłącznie widocznej części wejścia.

Na rzeczywistych plikach zweryfikowano 400001 wierszy GloVe 300d i po 2000000 wektorów fastText EN/PL. W zwartej unii zachowano odpowiednio 18853, 19285 i 31658 typów. Liczby pochodzą z odczytanych bajtów, nie z zaokrąglonych opisów wydawcy.

- SST-2 / GloVe: 93,11% typów train; 98,91% tokenów train i 98,69% tokenów val.
- SNLI / GloVe: 94,98% typów train; 99,21% tokenów train i 98,74% tokenów val.
- SST-2 / fastText: 94,26% typów train; 98,25% tokenów train i 98,07% tokenów val.
- SNLI / fastText: 97,55% typów train; 99,34% tokenów train i 98,83% tokenów val.
- PolEmo2 / fastText: 97,26% typów train; 95,17% tokenów train i 92,65% tokenów val.
- CDSC-E / fastText: 99,15% typów train; 99,77% tokenów train i 94,27% tokenów val.

W walidacji PolEmo2 do UNK trafia 7,23% tokenów, a w CDSC-E 5,70%. To wyjaśnia większość spadku pokrycia wystąpień w PL przy ustalonym słowniku train i min_freq=2; nie należy przypisywać całego spadku brakom pełnego źródła fastText. Nie zmieniono tych parametrów po obejrzeniu wyników. Różnice między pokryciem typów i tokenów wynikają z częstości słów oraz słownika modelu. Porównanie EN/PL dotyczy różnych zadań i korpusów; nie uzasadnia ogólnego rankingu języków lub metod embeddingowych.

## Pilot kosztu

`scripts/pilot_pretrained_bilstm.py --all` uruchamia 15 wariantów w osobnych procesach: trzy embeddingi EN i dwa PL, z A/B na obu zadaniach par. Każdy proces używa pełnego słownika train i rzeczywistych wektorów, ale trenuje tylko jedną zbalansowaną próbkę do 256 wierszy train oraz wykonuje forward do 64 wierszy val. Próbki są deterministyczne przy seedzie 42, bez powielania rzadkich klas; oryginalne indeksy i liczebności klas są zapisane w raporcie. Zbalansowanie pomaga objąć klasy, ale nie odtwarza rozkładu całego zbioru ani jego długości.

Ustawienia pilota: CPU, cztery wątki PyTorch, 300d, h=128, jedna warstwa, dropout 0.2, batch 32, Adam lr=0.001 i limity długości z konfiguracji runnera. Czas wczytania pretrained do już utworzonej macierzy, czas każdego batcha, czas forwardu val i długości wejść są raportowane osobno. Czas batcha obejmuje forward, backward i krok optymalizatora, ale nie czytanie danych, tokenizację ani collate DataLoadera. Nie jest czasem całego procesu. Każdy wariant ma jedno wykonanie pilota, bez przedziałów niepewności; liczby służą orientacyjnej kontroli kosztu, nie rankingowi wydajności. RSS obejmuje cały odrębny proces, w tym importy, pełne train/val, słownik i model; nie jest VRAM ani wyłącznie pamięcią modelu. Wykonanie jest sekwencyjne; końcowy pomiar wykonywany jest po testach projektu.

Kontrole pilota obejmują skończony loss, gradienty i wagi po treningu, prawidłowe prawdopodobieństwa oraz zgodność zwykłej predykcji ze ścieżką embeddingową i niezerowy gradient XAI. Nie dobieramy hiperparametrów na podstawie tego pilota, nie zapisujemy tych małych modeli jako wyników naukowych i nie raportujemy ich accuracy jako oceny jakości. Wyniki są w `results/bilstm_embedding_cost_pilot.json`. Nie wolno przeliczać wprost tych czasów na pełne epoki lub runtime T4. Pilot CUDA z pomiarem VRAM pozostaje wymagany przed dużymi treningami na Colabie.

Końcowy pomiar CPU zakończył wszystkie 15 wariantów, po zakończeniu testów projektu. Czas ośmiu batchy treningowych wyniósł 0,23-3,25 s, a szczytowe RSS całych procesów 492-914 MiB. Wszystkie kontrole skończoności przeszły; maksymalna różnica prawdopodobieństw zwykłego forwardu i ścieżki XAI wyniosła 0 w użytych kontrolnych wejściach. To pojedynczy mały pilot, bez pomiaru GPU i bez gwarancji czasu pełnego treningu.

Figury: [pokrycie PNG](../results/figures/embedding-pilot/embedding_coverage.png), [pokrycie PDF](../results/figures/embedding-pilot/embedding_coverage.pdf), [koszt CPU PNG](../results/figures/embedding-pilot/embedding_cpu_cost.png), [koszt CPU PDF](../results/figures/embedding-pilot/embedding_cpu_cost.pdf). Oba PDF wyrenderowano i sprawdzono wizualnie: tytuły, etykiety, zakresy osi, legendę i ograniczenia. Fingerprinty wejść i wyjść: `results/embedding_pilot_figures_verification.json`.

## Odtworzenie

Po pobraniu archiwów można odtworzyć każdy zwarty plik i raport; poniżej przykład PL. Nazwa źródła wybiera jawne wydanie z katalogu.

```bash
uv run --no-sync python scripts/prepare_pretrained_embeddings.py \
  --source-id fasttext_pl_300 \
  --archive data/large/embeddings/downloads/cc.pl.300.vec.gz

uv run --no-sync python scripts/pilot_pretrained_bilstm.py --all

uv run --no-sync python scripts/plot_embedding_pilot.py
```

Przy GloVe należy wskazać `--source-id glove_en_300` i ZIP, a przy EN fastText `--source-id fasttext_en_300` i odpowiedni gzip. Zmiana train/min_freq wymaga nowego przygotowania i nowych fingerprintów. Wznowienie tuningu nadal podlega kontroli kontekstu opisanej w [instrukcji runnera](Etap3%20-%20runner%20wariantow%20BiLSTM.md).

## Weryfikacja

Pełny zestaw: `uv run --no-sync pytest -q` - 679 passed, 8 skipped (CUDA). Ruff dla nowych plików Python i `git diff --check` bez błędów. Testy obejmują oba formaty kompresji, hashowanie pełnego źródła, odfiltrowanie nieużywanych słów, idempotencję, wykrycie uciętego pliku i niefinitywnego niewykorzystywanego wektora oraz deterministyczne, zbalansowane próbkowanie bez duplikowania rzadkich klas. Dodatkowa kontrola wszystkich rzeczywistych archiwów, compactów, manifestów i fingerprintów danych/implementacji: `results/pretrained_embedding_sources_verification.json`.

## Co dalej

[Przenośny pakiet i program pilota CUDA](Etap3%20-%20pakiet%20BiLSTM%20i%20pilot%20CUDA.md) są przygotowane i sprawdzone lokalnie; rzeczywisty pomiar GPU nadal czeka na wykonanie. Po jego odbiorze oraz wdrożeniu trwałego backupu/wznawiania uruchomić porównywalne tuningi i końcowe replikacje wariantów. Zachować oddzielne A/B i źródła, pełne budżety walidacyjne oraz test dopiero po selekcji. Powyższy pakiet nie kończy oczekujących ewaluacji XAI Transformerów: nadal wymagamy kompletnych wyników PolEmo2, SNLI i CDSC-E.
