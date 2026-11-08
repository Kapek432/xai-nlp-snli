# Etap 3 - runner eksperymentów XAI

`eval/explanation_runs.py` i CLI `scripts/evaluate_explanations.py` wykonują jeden jawnie określony job: dataset, checkpoint, seed treningu potwierdzony manifestem, metoda/seed wyjaśnienia, wersja próby oraz parametry XAI i comp/suff. Obecnie obsługiwane są istniejące scratch BiLSTM A/text oraz własne fine-tuningi DistilBERT/HerBERT, a metody to IG, gradient × input, occlusion, LIME, SHAP, attention rollout i random. Rollout wymaga transformera. TF-IDF, nowe embeddingi i wariant B będą dodawane wraz z ich adapterami i kontraktami.

## Przebieg i wznowienie

Dla każdego przykładu runner generuje wyjaśnienie, liczy comp/suff dla zadanych k i strategii, a następnie atomowo zapisuje kompletny plik JSON z SHA-256 treści. Ponowne uruchomienie tego samego polecenia waliduje wszystkie ukończone pliki i oblicza tylko brakujące ID. Błąd w przykładzie pozostawia wcześniejsze kompletne przykłady i osobną historię nieudanego wykonania. Plik statusu jest odtwarzany z rzeczywistych plików przykładów, aby przerwanie nie zmniejszało raportowanego postępu.

Wyniki są rozdzielone przez content-addressed `experiment_id`, a każda próba wykonania ma własny `run_id`. Tożsamość obejmuje wariant modelu, seed treningu, hash checkpointu, manifest treningu, manifest i dane próby, uporządkowane wybrane ID/treści/etykiety, target, metodę i seed, kroki/backend/skalę/agregację IG, strategię i maskę, k/ranking/batch, wersje bibliotek i urządzenie oraz hashe kodu. Zmiana istotnego ustawienia tworzy nowy katalog i zachowuje poprzednie wyniki.

Seed treningu pochodzi z zakończonego manifestu, a jego run_id musi zgadzać się z załadowanym wrapperem. Hash pliku BiLSTM albo wszystkich plików natywnego checkpointu transformera musi odpowiadać wyjściom tego treningu. Pliki transformera muszą należeć do jednego katalogu wyjściowego w manifeście. Prototyp transformera nie jest przyjmowany jako własny fine-tuning. Cała zawartość katalogu checkpointu jest kontrolowana ponownie przed użyciem cache, przed i po ładowaniu modelu oraz przed publikacją; dodanie alternatywnego pliku wag również unieważnia zgodność. Checkpoint, proof i próba pozostają związane z początkowymi fingerprintami także w manifeście wykonania.

Blokada `flock` na macOS/Linux/Colab odrzuca równoległy zapis tego samego joba i zwalnia się po zakończeniu procesu. Ukończonych przykładów nie nadpisujemy. Gotowy cache jest sprawdzany z historią i hashami, a potem zwracany bez ładowania modelu. Finalny manifest publikacji jest zapisywany po plikach wynikowych; jeśli proces przerwie publikację przed tym markerem, runner odbuduje wynik z poprawnych zapisanych przykładów. Brak pliku po już zatwierdzonej publikacji jest błędem integralności.

## Uruchomienie małej kontroli

```bash
uv run python scripts/evaluate_explanations.py \
  --dataset sst2 \
  --family bilstm \
  --checkpoint models/bilstm/sst2.pt \
  --training-manifest results/bilstm_train_run.json \
  --method random --method-seed 101 \
  --diagnostic --limit 10
```

To samo polecenie wznawia ten sam job. Domyślna próba to `paths.explain_subsets/<dataset>`, obecnie `data/processed/xai/full_v1/<dataset>`. Można wskazać ją jawnie przez `--cohort`. `--split full` wybiera pełną próbę XAI, a `--split slow` jej zagnieżdżony podzbiór; obie próby są walidowane przez loader manifestu.

Limit wymaga `--diagnostic`. Zmiana limitu lub przejście z diagnostic na pełną próbę tworzy odrębną definicję; nie promujemy zapisów pilota do kompletnego eksperymentu. Po usunięciu `--diagnostic --limit 10` runner wykona cały wybrany zbiór. Przed dużymi runami należy najpierw zmierzyć koszt na małej, zróżnicowanej próbie zgodnie z planem P4/P5.

Dla IG używamy `--method ig`, bez `--method-seed`. Opcje: `--steps`, `--ig-backend own|captum`, `--ig-score logit|probability`, `--aggregation sum|mean|max`; obecny baseline to pad. Gradient × input: `--method grad_x_input --grad-score logit|probability` i wspólne `--aggregation`; bez seedu metody. Occlusion: `--method occlusion` oraz opcjonalne `--occlusion-mode delete|mask`. LIME: `--method lime --lime-samples 500 --lime-kernel-width 25 --lime-alpha 1 --lime-mode delete|mask`. Random, LIME i SHAP wymagają jednego seedu 101/102/103; każda wartość ma osobny job. Trzy seedy random nie zastępują trzech treningów modelu.

Domyślne metryki obejmują delete i mask oraz k z konfiguracji. Można podać `--removals delete mask --k 1 5 10 20 50 --ranking signed`. Domyślna maska to rzeczywisty znacznik UNK słownika BiLSTM albo natywny mask_token transformera; `--mask-token` pozwala zadeklarować inny wariant i zmienia tożsamość joba. Semantyka pozostaje tekstową podmianą, nie stałą strukturalną maską PAD.

`--target` wymusza jeden indeks klasy; bez niego każdy przykład wyjaśnia pierwotną predykcję. `--device cuda` wymaga dostępnej CUDA i nie przełącza się na CPU. `--batch-size` ogranicza batch perturbacji. `--no-resume` odmawia użycia już istniejącego postępu; niezależny przebieg tego samego ustawienia można zapisać w nowym `--results-dir`.

Dla PolEmo i CDSC-E manifesty istniejących BiLSTM to odpowiednio `results/polemo2_bilstm_train_run.json` i `results/cdsc_e_bilstm_train_run.json`. EN korzysta z `results/bilstm_train_run.json`. Dla nowych transformerów należy wskazać katalog checkpointu zwrócony z własnego treningu i jego `manifest.json` z katalogu runu; model oraz tokenizer są ładowane lokalnie.

## Artefakty

Katalog joba to `results/experiments/<experiment_id>/`. Cały ten obszar pozostaje lokalny i jest ignorowany przez git.

- `progress/state.json`: pełna definicja i uporządkowane oczekiwane ID/hashe wejść.
- `progress/examples/*.json`: osobne kompletne wyjaśnienie i rekordy metryk per przykład, z checksumą.
- `progress/status.json`: liczba ukończonych i oczekiwanych przykładów.
- `runs/<run_id>/`: konfiguracja, fingerprinty wejść, kopie źródeł i wynik/status konkretnej próby wykonania.
- `examples.jsonl`: kompletna, uporządkowana publikacja per przykład z wyjaśnieniem i comp/suff. Każdy rekord metryki ma example_id, model/checkpoint/run, seed treningu, target, metodę/seed, k, strategię, prawdopodobieństwa i parametry perturbacji.
- `summary.json` i `explanation_evaluation_run.json`: zakres, liczebność, średnie dla konkretnego k/strategii, hashe zapisanych przykładów i manifest zatwierdzonego wykonania.

`complete` oznacza ukończenie danego joba. `cohort_complete` oznacza ukończenie całej wybranej próby full lub slow bez diagnostic. Nie oznacza to zamrożenia hiperparametrów na walidacji, ukończenia macierzy modeli/metod ani wykonania replikacji. Podsumowania pozostają oddzielne dla checkpointów i seedów; przyszły bootstrap będzie czytał te rekordy, bez ponownego generowania atrybucji.

Wznowienie wymaga zachowanych wejść i całego katalogu joba. Kopia kompletnego projektu może zostać przeniesiona do innej ścieżki przy zgodnym kodzie i środowisku. Wyczyszczenie dysku sesji Colaba wymaga odtworzenia plików z kopii. Obecna paczka treningowa Colaba pozostaje w wersji `61c4eb3`; nowy runner działa z bieżącego repozytorium i nie został dopisany do trwających sesji treningowych.

## Weryfikacja

```bash
uv run pytest -q tests/test_explanation_runs.py
```

45 testów runnera obejmuje prawdziwe małe checkpointy BiLSTM i transformera, trzy metody, przerwanie/wznowienie i gotowy cache bez modelu, checksumy i uszkodzoną publikację, izolację osi, portowalność katalogu, blokadę pisarza, cofnięty status i przerwany finalny zapis. Testy podmieniają także istniejący checkpoint/proof/cohort między ustaleniem tożsamości a wejściem do obliczeń oraz dodają plik do katalogu transformera na kolejnych granicach wykonania. Błędy wykryte w przeglądzie odtworzono przed poprawkami.

Rzeczywista kontrola użyła czterech zapisanych BiLSTM, random seed 101, k=0/50/100 i delete/mask, po dwa przykłady z każdej pełnej wersjonowanej próby. SST-2 przerwano po pierwszym kompletnym przykładzie, a wznowienie policzyło tylko drugi. Następnie wszystkie cztery joby użyły gotowego cache bez ładowania modelu. Sprawdzono historie, fingerprinty wejść, unikalne ID i końcowe publikacje. Raport: `results/explanation_runner_verification.json`. To 8 przykładów i 48 rekordów metryk w trybie diagnostic, bez porównania jakości metod.

Pełna regresja: 376 testów przechodzi, 3 lokalne skipy CUDA; lint i git diff --check bez błędów. Runner oraz poprawki pochodzenia wyników przeszły niezależny przegląd. [Bootstrap, przedziały ufności i sparowane różnice](Etap3%20-%20bootstrap%20i%20porownania.md) są wdrożone jako analiza zatwierdzonych wyników. Duże runy pozostają następnymi zadaniami P5.

Rozszerzenie metod: [gradient × input i LIME](Etap3%20-%20gradient%20i%20LIME.md) są podłączone do request/CLI, zapisu i wznowienia. Wersje lime/scikit-learn/scipy są częścią tożsamości. Maska sąsiedztwa metody jest oddzielona metadanymi od maski ewaluacji; przy delete-only protokół metryk zapisuje mask_token=None. Runner ma obecnie 55 przechodzących testów. Paczki trwającego treningu Colaba nie przebudowano.

Rozszerzenie P4: [SHAP i attention rollout](Etap3%20-%20SHAP%20i%20rollout.md). SHAP: --method shap --method-seed 101 --shap-max-evals 1025 --shap-mode delete|mask; minimalny budżet to 2*n+1 dla n widocznych cech, bez cichego zwiększania. Rollout: --method attention_rollout --aggregation sum|mean|max, wyłącznie distilbert/herbert, bez seedu metody. Jest niezależny od klasy; --target dotyczy jego metryk. Wersja SHAP i parametry obu metod są związane z ID/cache. Ustawienia API/UI pozostają osobnym zadaniem.
