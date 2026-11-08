# Etap 3 - runner wariantów embeddingów BiLSTM

## Co działa

`neural/bilstm_experiments.py` i `scripts/run_bilstm_variants.py` realizują planowanie, tuning na train/val i końcowe replikacje osobno dla każdego zbioru oraz embeddingu. Domyślną fazą CLI jest `plan`, która nie odczytuje danych ani wektorów i nie uruchamia treningu. Fazy wykonawcze obsługują CPU i CUDA; domyślnie używają CPU. Architektura tekstowa oraz warianty A/B dla par są wdrożone; B wybiera opcja `--architecture b`. [Opis i kontrole B](Etap3%20-%20bi-encoder%20B.md).

Konfiguracja `configs/bilstm_variants.yaml` określa wspólny wymiar 300 dla scratch, GloVe i fastText, aby wymiar sam nie rozróżniał tych porównań. Pozostaje wpływ różnych korpusów i procedur uczenia wektorów, liczby słów pokrytych przez źródło oraz zamrażania wag. Nie należy interpretować porównania jako izolacji samego algorytmu embeddingów. Historyczne scratch 100/200d i ich tuning nie są automatycznie używane jako wyniki tego eksperymentu.

Na każdy wariant przypada 16 prób: hidden_size 128/256, lr 0.001/0.0005, dropout 0.2/0.5, batch_size 32/64, przy 4 epokach i patience 2. Równość budżetu oznacza tę samą siatkę i limity epok, nie identyczny czas sprzętowy. Selekcja odbywa się przy seedzie 42 przez accuracy EN i macro-F1 PL; remisy rozstrzyga kolejność siatki. Końcowe treningi mają 12 epok, patience 3 i seedy 42/43/44. Wszystkie nadal wybierają checkpoint przez val; nie łączymy train i val. Limity długości pozostają jawne: SST-2 64, SNLI 128, PolEmo2 256, CDSC-E 128.

## Źródła wektorów

Katalog `configs/embedding_catalog.yaml` wskazuje planowane wydania: GloVe `glove.6B.300d.txt` dla EN i fastText `cc.en.300.vec` / `cc.pl.300.vec` dla EN/PL. GloVe 6B pochodzi z Wikipedii 2014 i Gigaword 5; pliki i licencja wektorów są opisane w [repozytorium autorów GloVe](https://github.com/stanfordnlp/GloVe). fastText Common Crawl/Wikipedia udostępnia wektory 300d, tekstowy nagłówek liczba/wymiar oraz odrębny mechanizm subword w modelu binarnym; korzystamy z tekstowego lookupu. Źródło i licencja CC BY-SA 3.0: [autorzy fastText](https://fasttext.cc/docs/en/crawl-vectors.html).

Pełne źródła zostały później [pobrane, zweryfikowane i przefiltrowane do słowników train](Etap3%20-%20rzeczywiste%20embeddingi%20i%20pilot%20BiLSTM.md). Raporty podają rzeczywiste hashe oraz ścieżki manifestów zwartych plików; nie wyznaczamy hashy z samych nazw lub adresów. Po pobraniu należy rozpakować właściwy tekst, zachować źródło/licencję i utworzyć manifest rzeczywistych bajtów skryptem rejestrującym. SHA-256 wiąże przebieg z lokalnym plikiem; samodzielnie wyliczony hash nie stanowi niezależnego podpisu autentyczności wydawcy. Rejestracja sprawdza cały tekst i jego wymiar, ale przy pustym słowniku kontrolnym nie wykrywa powtórzeń słów; duplikaty dotyczące słownika treningowego wykrywa właściwy loader.

Przykład rejestracji przygotowanego pliku fastText PL; polecenie nie pobiera go automatycznie. Należy wykonać z katalogu głównego repozytorium.

```bash
uv run --no-sync python scripts/register_embedding_source.py \
  --vectors data/large/embeddings/cc.pl.300.vec \
  --kind fasttext --language pl --version cc.pl.300.vec \
  --source https://fasttext.cc/docs/en/crawl-vectors.html \
  --dimension 300 --output results/large/embedding_sources/fasttext_pl.json
```

Skrypt zapisuje nowy JSON dopiero po kontroli pliku. Istniejącego manifestu nie nadpisuje. Domyślnie wagi są aktualizowane; `--freeze` tworzy konfigurację z zamrożoną całą macierzą, również UNK/SEP i niepokrytymi słowami. To osobny wariant parametrów, a nie domyślny element siatki.

## Polecenia

Przegląd planu scratch, bez treningu:

```bash
uv run --no-sync python scripts/run_bilstm_variants.py \
  --dataset sst2 --embedding scratch --phase plan
```

Tuning fastText PL po przygotowaniu i rejestracji pliku:

```bash
uv run --no-sync python scripts/run_bilstm_variants.py \
  --dataset polemo2 --embedding fasttext \
  --embedding-config results/large/embedding_sources/fasttext_pl.json \
  --phase tune --device cuda
```

Po zakończeniu wszystkich prób tuningowych:

```bash
uv run --no-sync python scripts/run_bilstm_variants.py \
  --dataset polemo2 --embedding fasttext \
  --embedding-config results/large/embedding_sources/fasttext_pl.json \
  --phase train --device cuda
```

`train` domyślnie wykonuje wszystkie trzy zadeklarowane seedy. Opcja `--seed 43` wybiera jedną replikację. Tuning domyślnie realizuje wszystkie brakujące próby. Opcjonalne `--max-new-trials 1` kończy po jednej nowej ukończonej próbie, a ponowienie wznawia po sprawdzonych wynikach. Cache nie zużywa tego limitu. Opcja jest dostępna tylko dla tuningu. `--no-resume` uruchamia nowe wykonania, zachowując dotychczasową historię.

## Integralność i rozdzielenie danych

Tuning odczytuje wyłącznie train/val oraz summary.json; test.parquet może być nieobecny i tuning nadal działa. Summary może zawierać metadane testu z etapu przygotowania. Nazwa wariantu, seed, etap tuning/final, parametry, bajty danych/wektorów, źródła implementacji i wersje bibliotek wiążą definicję eksperymentu. Zmiana kontekstu prowadzi do nowego namespace i wymaga nowej selekcji. Nowe runy mają storage_schema=2: ścieżki wektorów, historii i checkpointów są względne. [Backup i wznowienie między VM](Etap3%20-%20trwaly%20postep%20treningow%20BiLSTM.md) zachowują ten sam kontekst na nowym katalogu; starsze runy z absolutnymi ścieżkami pozostają osobne.

Przed końcowymi treningami runner odtwarza wszystkie identyfikatory prób i weryfikuje manifesty oraz hashe ich wyników i checkpointów, w tym opublikowanych kopii. Następnie ponownie wybiera maksimum na val i sprawdza zgodność z selection.json. Plik testu jest fingerprintowany jako wejście finalnego runu; jego rekordy są odczytywane i oceniane po treningu. Sprawdzana jest rozłączność tekstów/par testu z train/val. Zmiany wejść podczas runu blokują publikację.

Checkpointy trafiają do `models/experiments/<protocol>/<variant>/seed-<n>/<experiment>/<run>/model.pt`, a wyniki i pełne manifesty do `results/experiments/<experiment>/runs/<run>/`. Wspólny `ExperimentRun` zapisuje historię i publikację w dozwolonym namespace. Nie publikujemy pod legacy `models/bilstm/sst2.pt`, `snli.pt`, `polemo2.pt` lub `cdsc_e.pt`. Wyniki zawierają liczby parametrów całkowitych i trenowanych, metryki, wybrany run val oraz raport embeddingów. Przed publikacją wykonywany jest round-trip wszystkich tensorów i metadanych checkpointu.

Wznowienie dotyczy ukończonych prób i replikacji. Przerwana epoka jest restartowana jako nowe wykonanie; runner nie zapisuje jeszcze optymalizatora ani postępu wewnątrz epoki a [nowy kontroler](Etap3%20-%20trwaly%20postep%20treningow%20BiLSTM.md) zapewnia przyrostowy backup ukończonych runów i restore między VM. Nie zastępuje kontrolera oczekujących przebiegów XAI. Zepsute pliki cache są odrzucane, zamiast automatycznie uznawać je za nowe wyniki.

## Weryfikacja i status

`tests/test_bilstm_experiments.py` obejmuje rzeczywiste małe treningi CPU dla SST-2, SNLI, PolEmo2 i CDSC-E, wznowienie ograniczonej paczki prób, pełną selekcję, końcowe replikacje, izolację namespace, brak testu podczas tuningu, odrzucenie zmienionej selekcji i checkpointu oraz CLI rejestracji wektorów. Używa syntetycznych źródeł i danych, nie stanowi wyniku naukowego. Planowanie CLI i pomoc rejestratora zostały także uruchomione bezpośrednio.

Kontrola końcowa: `uv run --no-sync pytest -q` - 663 passed, 8 skipped (CUDA); Ruff dla nowych plików Python i `git diff --check` bez błędów.

Pełne treningi pretrained oraz docelowe porównanie jakości A/B pozostają do wykonania. Rzeczywiste pokrycie train/val zostało zmierzone. Adapter XAI B jest wdrożony i sprawdzony na małych modelach CPU. Oczekujące wyniki XAI PolEmo2, SNLI i CDSC-E są niezależne od tego pakietu i nadal wymagają odbioru, walidacji i importu.
