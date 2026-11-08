# Etap 3 - metryki wierności comp/suff

`eval/faithfulness.py` udostępnia działające comprehensiveness i sufficiency. Obie metryki mierzą zmianę prawdopodobieństwa tej samej klasy docelowej po perturbacji tekstu. Target pochodzi z `Explanation.metadata.target_index`, a gdy go nie podano, z argmax oryginalnego wejścia. Zmiana zwycięskiej klasy po perturbacji nie zmienia targetu.

## Definicje i interpretacja

**Comprehensiveness:** p(target | oryginał) - p(target | po usunięciu top-k). Większa wartość oznacza większy spadek prawdopodobieństwa po usunięciu wskazanych słów. Wartość ujemna oznacza wzrost prawdopodobieństwa po usunięciu i pozostaje ujemna w raporcie.

**Sufficiency:** p(target | oryginał) - p(target | po pozostawieniu tylko top-k). Mniejsza wartość oznacza mniejszy spadek po pozostawieniu wybranej treści. Wartość ujemna oznacza wzrost prawdopodobieństwa po perturbacji. Nie obcinamy jej do zera.

Obie metryki opisują zachowanie konkretnego modelu po konkretnej tekstowej perturbacji. Usuwanie lub maskowanie może tworzyć wejścia spoza rozkładu treningowego; wynik nie dowodzi przyczynowości ani poprawności językowej wyjaśnienia. Delete i mask raportujemy oddzielnie. Dla BiLSTM jawna maska `<unk>` oznacza podmianę na UNK, a nie zachowanie strukturalnej maski PAD.

Top-k liczymy na wystąpieniach widocznych słów z zaokrągleniem w górę: ceil(k% × liczba widocznych słów). Dodatnie k na niepustej liście wybiera co najmniej jedno słowo. Remisy rozstrzyga oryginalna kolejność, P przed H. Domyślny ranking to signed; wariant absolute jest jawny i zapisywany w rekordzie. Wspólna definicja słowa obejmuje osobne wystąpienia części interpunkcji.

Comp przy k=0 i suff przy k=100 nie zmieniają wejścia i wynoszą dokładnie zero. Korzystają z oryginalnego prawdopodobieństwa także dla wejścia obciętego. Puste słowa nie tworzą sztucznego wywołania dla usuniętej treści. Pozostałe perturbacje używają wyłącznie widocznego prefiksu każdego segmentu i zachowują widoczne markery strukturalne. Po zmianie tekst jest ponownie kodowany, więc mogą zmienić się pozycje, liczba tokenów i maski; nie jest to perturbacja embeddingów ze stałymi maskami.

## Użycie

```python
from explain.occlusion import explain_occlusion
from eval.faithfulness import evaluate_faithfulness

# model: załadowany adapter; texts: oryginalne teksty lub pary NLI.
explanations = explain_occlusion(model, texts, task=model.dataset_id)
records = evaluate_faithfulness(
    model,
    texts,
    explanations,
    k_percents=[1, 5, 10, 20, 50],
    removal="delete",
    ranking="signed",
    batch_size=32,
)
```

Dla maskowania należy przekazać `removal="mask"` i jawny `mask_token`, np. `model.vocab.UNK` dla BiLSTM. Gdy model ma tokenizer z natywnym `mask_token`, evaluator może pobrać ten znacznik automatycznie. Nie zgaduje uniwersalnej maski.

`evaluate_faithfulness` zwraca płaskie rekordy per przykład/k: indeks przykładu, metoda, seed wyjaśnienia, model/run/task, target i oryginalna predykcja, zadane i efektywne k, liczba widocznych i wybranych słów, ich indeksy, ranking, strategia i maska, bazowe/perturbowane prawdopodobieństwa oraz comp/suff. Zapisywane są także pokrycie wejścia i granice widocznego źródła. `example_elapsed_seconds` jest wspólnym kosztem ewaluacji przykładu dla wszystkich k, powtórzonym w jego rekordach; nie należy sumować go po k.

`comprehensiveness` i `sufficiency` zachowują zwięzły interfejs `list[dict[str, float]]`, np. `[{"k_1": ..., "k_50": ...}]`, i liczą tylko swoją metrykę. Wspólny evaluator pozwala współdzielić predykcje obu metryk. Identyczne tekstowe perturbacje w obrębie przykładu są liczone raz, a `batch_size` ogranicza rozmiar pojedynczego wywołania prawdopodobieństw.

Evaluator odrzuca niezgodną liczbę wyjaśnień, brakujące lub zdublowane słowa, błędne offsety/segmenty, atrybucje typu feature oraz niefinitywne ważności. Każde wyjaśnienie musi pokrywać dokładnie modelowo widoczne wystąpienia. Gdy dostępne są metadane, sprawdzane są dataset, oryginalna predykcja i identyfikator runu. Pełne powiązanie z hashem checkpointu i wersją próby będzie obowiązkiem runnera; same opcjonalne metadane wyjaśnienia nie zastępują manifestu eksperymentu.

## Weryfikacja

```bash
uv run pytest -q tests/test_faithfulness.py
uv run python scripts/verify_faithfulness.py
```

Testy obejmują ręcznie policzony model, zmianę argmax, jawny target niebędący argmax, ujemne wyniki, signed/absolute, remisy i zera, maskowanie NLI, puste wejścia, granice k, walidację wyjaśnień, deduplikację i ograniczone batche. Testy małych adapterów obejmują cztery zadania i obie rodziny neuralne. Kontrola zachowuje strukturalny marker w segmencie NLI i potwierdza niezmienność predykcji modelu po ewaluacji.

Skrypt kontrolny używa czterech istniejących BiLSTM i po jednym przykładzie konfiguracyjnym, trzech metod (IG own z 8 krokami, occlusion delete, random seed 101), dwóch strategii delete/mask i k=0/50/100. Każdy wynik odtwarza osobnym wywołaniem modelu dla tej perturbacji. W wykonanym przebiegu największa różnica wyniosła około 2,98e-7. Raport i manifest z hashami źródeł/checkpointów: `results/faithfulness_verification.json` oraz `results/faithfulness_verification_run.json`. Pełna historia pozostaje poza gitem. To 72 rekordy diagnostyczne z czterech wejść, nie 72 niezależne przykłady ani porównanie jakości metod na próbie badawczej.

Lokalna regresja: 331 testów przechodzi, 3 testy CUDA są pominięte. Przegląd rdzenia metryk nie wykazał ustaleń wymagających poprawki. Ten pakiet kończy implementację i kontrolę comp/suff; [Runner z checkpointowymi tożsamościami i trwałym wznowieniem](Etap3%20-%20runner%20eksperymentow.md) jest wdrożony. [Bootstrap i sparowane różnice](Etap3%20-%20bootstrap%20i%20porownania.md) są wdrożone; pełne wyniki EN/PL pozostają kolejnym zadaniem P5. Paczka bieżącego treningu Colaba zachowuje poprzednią wersję.
