# Etap 3 - gradient × input i LIME

Zaimplementowano `explain/grad_x_input.py` i `explain/lime_expl.py`. Obie metody zwracają pełną listę widocznych wystąpień z offsetami Unicode i segmentami, zachowują oryginalną predykcję oraz stały target i działają z comp/suff, runnerem oraz analizą zapisanych wyników. Nie odblokowano jeszcze flag interfejsu aplikacji; integracja API/UI pozostaje pakietem P6.

## Gradient × input

Dla wyjścia wybranej klasy f i oryginalnego embeddingu x liczymy x ⊙ grad f(x), a następnie sumujemy współrzędne embeddingu dla tokenu. Jest to lokalna pochodna w punkcie wejścia. Metoda nie całkuje ścieżki i nie raportuje kontroli zupełności względem baseline’u.

Domyślnie różniczkujemy logit, opcjonalnie softmax probability. Współrzędne strukturalnych tokenów są wykluczone, a agregacja sum/mean/max i projekcja podsłów na źródłowe słowa są takie jak w IG. Target może być podany jawnie albo pochodzi z oryginalnego argmax każdego przykładu. Metoda korzysta z odłączonego tensora embeddingów i `autograd.grad`, więc nie akumuluje gradientów parametrów modelu. Działa także przy wywołaniu wewnątrz `torch.no_grad()`.

```python
from explain.grad_x_input import explain_grad_x_input

explanations = explain_grad_x_input(
    model,
    texts,
    task=model.dataset_id,
    score="logit",
    aggregation="sum",
)
```

Metadane zawierają formułę, skalę wyjścia, agregację, target, wartość wyjścia, surową sumę atrybucji, run modelu, pokrycie i czas. Suma atrybucji nie jest deklarowana jako zupełna dekompozycja różnicy wyjść.

## LIME na wystąpieniach słów

LIME korzysta z `LimeBase.explain_instance_with_data` i ważonej Ridge z interceptem. Interfejs potwierdzono w [oficjalnej dokumentacji LIME](https://lime-ml.readthedocs.io/en/latest/lime.html#lime.lime_base.LimeBase.explain_instance_with_data) i źródłach zainstalowanej wersji. Wyszukiwanie Context7 nie udostępniło właściwego indeksu biblioteki Python, więc wykorzystano ten pierwotny interfejs.

Każde widoczne wystąpienie jest osobną binarną cechą. Powtórzone słowa mają oddzielne kolumny i offsety; P i H pozostają osobnymi segmentami. Pierwszy wiersz sąsiedztwa oznacza oryginalne wejście i korzysta z jego rzeczywistego prawdopodobieństwa, także po truncation. Pozostałe wiersze losują liczbę nieobecnych wystąpień jednolicie od 1 do n, a następnie ich indeksy bez zwracania. Wariant tekstu powstaje przez wspólną perturbację delete/mask. Ukryty sufiks nie pojawia się w sąsiedztwie, a zachowane markery strukturalne pozostają w tekście.

Odległość to 100 × cosine distance w binarnej przestrzeni obecności słów. Kernel ma postać exp(-d²/(2 × kernel_width²)); domyślny width to 25. Wszystkie cechy uczestniczą w regresji (`feature_selection=none`), a współczynniki wracają w kolejności źródłowej. Domyślny `ridge_alpha=1` regularizuje współczynniki, z niekaranym interceptem. Budżet 500 i te ustawienia są jawnymi parametrami wykonawczymi; nie oznaczają wyboru optymalnego wariantu na walidacji. Mała liczba próbek nie gwarantuje identyfikowalności wszystkich cech bez regularizacji.

Losowanie korzysta z lokalnego MT19937/RandomState z 32-bitowym seedem wyprowadzonym z SHA-256(lime, seed, task, input). Wynik dla tego samego wejścia i seedu nie zależy od kolejności batcha. Globalny RNG nie jest modyfikowany. Identyczne tekstowe perturbacje współdzielą wywołanie modelu; krotność wylosowanych wierszy nadal uczestniczy w ważonej regresji.

```python
from explain.lime_expl import explain_lime

explanations = explain_lime(
    model,
    texts,
    task=model.dataset_id,
    seed=101,
    num_samples=500,
    kernel_width=25,
    ridge_alpha=1,
    mode="delete",
    batch_size=32,
)
```

Mask wymaga jawnego znacznika albo natywnego `mask_token`. Puste widoczne słowa zwracają pustą listę i `fit_skipped=no_visible_words`. Metadane obejmują seed i seed pochodny, hash sąsiedztwa, budżet, kernel, regularizację, liczbę cech/unikalnych zapytań, intercept, ważone R², lokalną predykcję i jej błąd względem rzeczywistego wyjścia. R² opisuje dopasowanie surrogate do wylosowanego sąsiedztwa; nie dowodzi poprawności wyjaśnienia. Liniowa lokalna predykcja może wykraczać poza zakres prawdopodobieństw.

Wartości atrybucji metod mają różne skale. Do porównywania wpływu wskazanych słów wykorzystujemy wspólny target, ranking i comp/suff, z zachowaniem ujemnych wartości.

## Runner

Gradient × input jest deterministyczny i nie przyjmuje `--method-seed`:

```bash
uv run python scripts/evaluate_explanations.py \
  --dataset sst2 --family bilstm \
  --checkpoint models/bilstm/sst2.pt \
  --training-manifest results/bilstm_train_run.json \
  --method grad_x_input --grad-score logit --aggregation sum \
  --diagnostic --limit 10
```

LIME wymaga jednego z seedów protokołu 101/102/103:

```bash
uv run python scripts/evaluate_explanations.py \
  --dataset sst2 --family bilstm \
  --checkpoint models/bilstm/sst2.pt \
  --training-manifest results/bilstm_train_run.json \
  --method lime --method-seed 101 \
  --lime-samples 500 --lime-kernel-width 25 --lime-alpha 1 --lime-mode delete \
  --diagnostic --limit 10
```

Tożsamość joba zapisuje score/agregację/formułę gradient × input lub parametry próbki/kernela/Ridge/strategii LIME, seed oraz wersje lime/scikit-learn/scipy. Marker używany do wygenerowania wyjaśnienia jest zapisany w `method_options`. W protokole metryk marker występuje tylko wtedy, gdy ewaluacja obejmuje mask; LIME-mask i occlusion-mask można więc uczciwie porównać z inną metodą przy wspólnych metrykach delete-only. Zmiany ustawień i wersji rozdzielają cache zgodnie z [kontraktem runnera](Etap3%20-%20runner%20eksperymentow.md).

## Dowody poprawności

44 testy metod obejmują analityczny model liniowy/nieliniowy, pochodną probability, jawny target, no_grad i zachowanie gradientów parametrów, wzorcową ważoną Ridge, znaki współczynników, powtórzenia/P-H, seed i kolejność batcha, maskowanie, puste wejście, ucinanie i markery strukturalne. Małe adaptery obejmują cztery zadania na BiLSTM i transformerach. Runner ma 55 testów, w tym obie nowe metody na natywnym checkpointcie transformera, wznowienie, CLI, izolację parametrów i wersji biblioteki oraz poprawkę markerów w delete-only.

Kontrola rzeczywistych BiLSTM użyła po dwóch przykładach full_v1 dla SST-2, SNLI, PolEmo i CDSC-E: 8 unikalnych przykładów, 16 wyjaśnień dwóch metod i 96 rekordów comp/suff. LIME używał diagnostycznie 32 próbek, seedu 101, width 25 i alpha 1. Wszystkie 8 jobów wznowiono z cache; sprawdzono historie i 4 sparowane porównania diagnostyczne. Raport: `results/gradient_lime_verification.json`; pełne joby i analiza pozostają lokalnie w ignorowanych katalogach. To kontrola pipeline’u, bez oceniania przewagi metod lub doboru hiperparametrów na teście.

Pełne próby, replikacje 42/43/44 i 101/102/103, pomiar kosztu na zróżnicowanych przykładach i walidacja ustawień pozostają do wykonania. Bieżąca paczka treningowa Colaba zachowuje poprzednią wersję.

Końcowa regresja: 472 przechodzące testy, 3 lokalne skipy CUDA. Lint zmienionych plików, CLI --help i git diff --check bez błędów. Niezależny przegląd metod oraz integracji zakończono po poprawce rozdzielenia markerów. Zależności projektu i lockfile pozostają w dotychczasowych wersjach.
