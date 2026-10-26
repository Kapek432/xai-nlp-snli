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

## Następne pakiety

- [ ] Dokończyć P0: macierz modeli/wariantów i rejestr runów, konfiguracja seedów oraz siatka ablacji zamrażana na walidacji.
- [ ] P1: wspólne słowa i perturbacje, tensorowy forward BiLSTM i adapter gradientowy.
- [ ] P2: wrapper i treningi DistilBERT/HerBERT.
- [ ] P3: embeddingi pretrained i bi-encoder B.
- [ ] P4: metody XAI i testy RQ2.
- [ ] P5: runner, comp/suff i bootstrap.
- [ ] P6: prawdziwe porównania w aplikacji, potem materiały spotkania 3.
