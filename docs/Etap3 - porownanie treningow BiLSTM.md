# Etap 3 - porównanie pełnych treningów BiLSTM

## Zakres i sposób porównania

Analiza obejmuje wszystkie 45 końcowych modeli: 15 wariantów, każdy z seedami 42/43/44. Konfiguracje dobrano wcześniej na val w 240 próbach tuningu. Porównanie testowe nie zmienia konfiguracji ani nie wybiera seedu do XAI. Diagnostyka predykcji i IG korzysta zawsze z seedu 42 oraz pierwszych dwóch wierszy testowych (IG: pierwszy wiersz), bez wybierania przykładów po wyniku.

Raport podaje średnią i odchylenie standardowe próby z trzech seedów. SD opisuje zmienność treningu na stałym podziale danych; nie jest przedziałem ufności, błędem standardowym ani miarą niepewności dla całej populacji tekstów. Nie wykonujemy testów istotności na trzech replikacjach. Wnioski dotyczą odebranych konfiguracji, a nie wszystkich możliwych hiperparametrów.

## Wyniki końcowe

Poniżej testowe macro-F1 w procentach, średnia ± SD. Pełne accuracy, macro-F1, weighted-F1, wartości każdego seedu, liczebności testu i identyfikatory runów są w [bilstm_training_comparison.json](../results/bilstm_training_comparison.json).

- `cdsc_e--bilstm--a--fasttext`: 52.85 ± 1.44% (test n=1000).
- `cdsc_e--bilstm--a--scratch`: 58.85 ± 1.32% (test n=1000).
- `cdsc_e--bilstm--b--fasttext`: 79.17 ± 1.23% (test n=1000).
- `cdsc_e--bilstm--b--scratch`: 84.46 ± 0.97% (test n=1000).
- `polemo2--bilstm--text--fasttext`: 78.94 ± 0.70% (test n=722).
- `polemo2--bilstm--text--scratch`: 76.94 ± 0.37% (test n=722).
- `snli--bilstm--a--fasttext`: 64.68 ± 0.39% (test n=9824).
- `snli--bilstm--a--glove`: 65.25 ± 0.15% (test n=9824).
- `snli--bilstm--a--scratch`: 62.73 ± 0.57% (test n=9824).
- `snli--bilstm--b--fasttext`: 70.73 ± 0.36% (test n=9824).
- `snli--bilstm--b--glove`: 74.66 ± 0.10% (test n=9824).
- `snli--bilstm--b--scratch`: 70.27 ± 0.16% (test n=9824).
- `sst2--bilstm--text--fasttext`: 84.24 ± 0.70% (test n=872).
- `sst2--bilstm--text--glove`: 82.74 ± 0.38% (test n=872).
- `sst2--bilstm--text--scratch`: 84.01 ± 0.94% (test n=872).

![BiLSTM - testowe macro-F1, trzy seedy i SD](../results/figures/bilstm-training/bilstm_test_macro_f1.png)

Wykres: [PNG](../results/figures/bilstm-training/bilstm_test_macro_f1.png), [PDF](../results/figures/bilstm-training/bilstm_test_macro_f1.pdf). Osie Y mają różne zakresy między zbiorami; wielkości efektów należy odczytywać z liczb. Punkty to pojedyncze seedy, romb to średnia, belki to SD.

## Architektury i embeddingi

Architektura A koduje parę zdań jako wspólną sekwencję, a B osobno koduje oba zdania współdzielonym BiLSTM i porównuje ich reprezentacje. Dla każdego embeddingu obliczono sparowane różnice B minus A dla tych samych seedów. Ponieważ każdy wariant przechodzi własny tuning, jest to porównanie dostrojonych wariantów; nie izoluje wyłącznie mechanizmu architektury przy identycznych hiperparametrach.

- `cdsc_e--bilstm--b--fasttext` względem A: +26.33 pp macro-F1, SD różnic 1.16 pp.
- `cdsc_e--bilstm--b--scratch` względem A: +25.61 pp macro-F1, SD różnic 2.29 pp.
- `snli--bilstm--b--fasttext` względem A: +6.05 pp macro-F1, SD różnic 0.63 pp.
- `snli--bilstm--b--glove` względem A: +9.41 pp macro-F1, SD różnic 0.24 pp.
- `snli--bilstm--b--scratch` względem A: +7.54 pp macro-F1, SD różnic 0.73 pp.

Na SST-2 fastText i scratch mają zbliżone średnie (84.24% i 84.01%), a GloVe niższą (82.74%). Na PolEmo2 fastText ma wyższą średnią niż scratch o około 2.00 pp. Na SNLI najwyższa średnia występuje dla B/GloVe (74.66%). Na CDSC-E scratch przewyższa fastText w obu architekturach, a B/scratch osiąga 84.46%. Gotowe embeddingi nie poprawiają zatem każdego odebranego wariantu. Są to opisy obserwowanych wyników testowych, bez deklaracji istotności i bez wybierania modeli do dalszej oceny na podstawie testu.

## Predykcje i Integrated Gradients

Sprawdzono na CPU wszystkie 15 checkpointów seedu 42: normalizację i skończoność prawdopodobieństw, predykcje pojedynczo i w batchu oraz zgodność adaptera gradientowego z predykcją. Maksymalna różnica batch/predykcja pojedyncza wyniosła 2.38e-07, a adapter/predykcja 2.38e-07. To 30 diagnostycznych predykcji; nie przeliczano ponownie pełnych metryk testowych 45 modeli i nie wykonano tutaj nowej kontroli CUDA.

Dla pierwszego wiersza testowego każdego wariantu porównano własne IG i Captum przy 32 krokach midpoint, tym samym celu, baseline PAD i score logit. Maksymalna różnica ważności słowa wyniosła 1.43e-6. Obie implementacje są numerycznie zgodne na tych przykładach, ale ich zgodność nie gwarantuje poprawnej aproksymacji całki. Osobno zmierzono błąd zupełności na surowych atrybucjach przed agregacją.

Próg diagnostyczny to bezwzględny błąd zupełności ≤ 0.01 jednostki logitu. To jawny próg roboczy kontroli numerycznej, nie kryterium jakości wyjaśnienia ani dowód zbieżności dla innych tekstów. Każdy model sprawdzono przy 32 i 128 krokach; jeśli przy 128 błąd przekraczał próg, dodano 512, a następnie do 2048 kroków. Pełna historia pomiarów i jawne flagi są w [bilstm_trained_models_smoke_verification.json](../results/bilstm_trained_models_smoke_verification.json).

- 14/15 modeli zmieściło się w progu dla badanego przykładu. Dla SNLI B/scratch potrzeba było 2048 kroków (błąd około 0.00506), a dla SST-2 scratch 512 kroków (około 0.0000935). Stałe 32 kroki nie wystarczają dla wszystkich nowych checkpointów.
- PolEmo2 scratch nie spełniło progu nawet przy 2048 krokach: błąd wynosił około -6.576 logitu, a przy 128 krokach około +85.048. Nie traktujemy tego IG jako gotowego do oceny jakości ani prezentacji merytorycznych atrybucji. Nie dowodzi to błędu klasyfikacji; wskazuje problem numeryczny całkowania dla tej ścieżki i przykładu. W tej diagnostyce nie zmieniano baseline ani modelu.

Następny krok dla IG to diagnostyka ścieżki PolEmo2 scratch i walidacja budżetu integracji na większej, ustalonej próbce. Ewentualna zmiana baseline lub reguły całkowania wymaga jawnego wariantu protokołu i ponownej kontroli, bez ukrywania obecnego niepowodzenia. Nie wymaga to automatycznie powtórzenia treningów. Pełna ewaluacja XAI nowych BiLSTM oraz integracja modeli z aplikacją pozostają kolejnymi zadaniami; bieżące eksperymenty XAI Transformerów są osobnym zakresem.

Kontrola kodu: 45 passed, 1 skipped (CUDA) dla testów agregacji, adaptera gradientowego i IG; Ruff i git diff --check przeszły. Wykres PNG sprawdzono wizualnie.

## Odtworzenie analizy

```bash
uv run --no-sync python scripts/compare_bilstm_training.py \
  --restored-root results/large/bilstm_training_received_41462daecf32
```

Skrypt wymaga kompletnego, zweryfikowanego odbioru, odrzuca brakujące lub powielone seedy i różne konteksty w obrębie wariantu. Przed ładowaniem checkpointu sprawdza jego hash względem manifestu historii. Nie trenuje modeli ponownie. Wagi i odtworzone wejście pozostają w `results/large/`, poza Git.

## Dalsza diagnostyka IG

[Diagnostyka ścieżki IG](Etap3%20-%20diagnostyka%20sciezki%20IG%20BiLSTM.md) wyjaśnia problem wiersza 0 i pokazuje skuteczne całkowanie adaptacyjne. Dłuższy przykład ujawnił dodatkowe ograniczenie precyzji PAD. Eksperymentalny baseline UNK poprawia stabilność, ale nie przeszedł pełnej najostrzejszej kontroli na wszystkich trzech przykładach. Pełna ewaluacja IG nadal wymaga jawnego wariantu protokołu i walidacji; wcześniejsze błędy i wyniki zachowano.
