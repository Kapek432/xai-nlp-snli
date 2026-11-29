# XAI w NLP - porównanie metod i artefakty NLI

Projekt ze Studia Projektowego bada lokalne wyjaśnienia modeli NLP w dwóch zadaniach. Sentyment oceniamy na angielskim SST-2 i polskim PolEmo2.0-IN, a rozpoznawanie wynikania tekstowego (NLI) na angielskim SNLI i polskim CDSC-E. e-SNLI służy do osobnego porównania wyjaśnień z zaznaczeniami ludzi.

Porównujemy TF-IDF z regresją logistyczną, BiLSTM oraz Transformery DistilBERT i HerBERT. W NLI BiLSTM A koduje parę jako jeden ciąg, a BiLSTM B koduje przesłankę i hipotezę osobno tym samym enkoderem. Badane metody XAI to Integrated Gradients (IG), gradient × wejście, okluzja, LIME, SHAP i attention rollout, z losowym rankingiem jako kontrolą. Dostępność metod zależy od modelu.

- [Raport końcowy LaTeX](report/main.tex) i [wnioski dla RQ1-RQ4 oraz H1-H4](report/sections/wnioski.tex)
- [Prezentacja na spotkanie 4](report/prezentacje/spotkanie4/spotkanie4.pdf) i [plan mówienia](report/prezentacje/spotkanie4/Spotkanie4%20-%20plan%20m%C3%B3wienia.md)
- [Dokumentacja eksperymentów i komendy odtwarzania](docs/Spotkanie4%20-%20start%20ewaluacji.md)

Raport PDF powstaje lokalnie z aktualnych źródeł. Po zmianach w raporcie uruchom z katalogu projektu `cd report && tectonic main.tex`, a następnie otwórz `report/main.pdf` z głównego katalogu projektu.

## Uruchomienie aplikacji

Wymagania to Python 3.11-3.13 (zalecany 3.12), [uv](https://github.com/astral-sh/uv), Node.js 22.12+ i npm.

```bash
git clone https://github.com/Kapek432/xai-nlp-snli.git
cd xai-nlp-snli
uv sync --locked --group dev --python 3.12
```

Uruchom backend z katalogu głównego repozytorium.

```bash
uv run uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

W drugim terminalu, również z katalogu głównego, uruchom frontend.

```bash
cd web
npm ci
npm run dev
```

Otwórz [aplikację](http://localhost:5173/) lub adres wypisany przez frontend, jeśli domyślny port jest zajęty. Stan backendu sprawdzisz pod [`/api/health`](http://127.0.0.1:8000/api/health), a dostępność wag pod [`/api/models`](http://127.0.0.1:8000/api/models). Pole `available` wskazuje, czy dany model jest dostępny do użycia.

Zakładki **Wierność**, **Artefakty NLI**, **Zgodność z e-SNLI** i **Ablacje** korzystają z zapisanych eksportów w [`web/public/`](web/public/). Pokazują wyniki od razu po sklonowaniu repozytorium. Zakładka **Wyniki modeli** odczytuje zapisane metryki i dostępne wykresy z API. **Eksplorator** i **Porównanie metod** do obliczeń na własnym tekście potrzebują checkpointu wybranego modelu. Ścieżki modeli i wykresów ustala [`configs/config.yaml`](configs/config.yaml).

## Przeniesienie kompletu zasobów aplikacji

Obie osoby powinny mieć tę samą wersję projektu i zależności z instrukcji uruchomienia. Nadawca uruchamia w katalogu projektu:

```bash
uv run python scripts/export_ui_assets.py
```

Powstaje `output/ui_assets.zip`. Paczka zawiera wszystkie modele wskazane w `app.models`, razem z tokenizerami Transformerów, metryki CSV, skonfigurowane wykresy galerii oraz zasoby `web/public`, w tym eksporty XAI i logo. Zachowuje ścieżki względem katalogu projektu, również dla modeli zapisanych w `results/experiments/` i `results/large/`. Aktualny zestaw obejmuje 26 modeli i około 4,73 GB danych przed kompresją. Podgląd listy plików i rozmiaru daje `uv run python scripts/export_ui_assets.py --list`. Inne miejsce zapisu można wybrać przez `--output /sciezka/ui_assets.zip`. Ponowny eksport wymaga nowej nazwy pliku lub usunięcia poprzedniego ZIP-a.

Odbiorca kopiuje ZIP na swój komputer i uruchamia w katalogu swojej kopii projektu:

```bash
uv run python scripts/import_ui_assets.py /sciezka/do/ui_assets.zip
```

Import sprawdza sumy SHA-256, kompletność paczki oraz zgodność ścieżek modeli i galerii z konfiguracją projektu. Następnie zapisuje pliki pod właściwymi ścieżkami i pokazuje postęp. Identyczne pliki są pomijane, więc po przerwaniu można ponowić tę samą komendę. Jeśli istnieją inne wersje zasobów, skrypt wskazuje konflikt przed rozpoczęciem zapisu. Aby świadomie zastąpić je zawartością otrzymanej paczki, dodaj `--replace`:

```bash
uv run python scripts/import_ui_assets.py /sciezka/do/ui_assets.zip --replace
```

Po imporcie uruchom backend i frontend zgodnie z wcześniejszą instrukcją. Modele Transformerów mają lokalne tokenizery i wagi. Pliki BiLSTM zawierają wyuczone embeddingi oraz słownik. Wystarczają one do predykcji i wyjaśnień na własnym tekście. Ponowne treningi i odtwarzanie eksperymentów korzystają dodatkowo z danych opisanych poniżej.

## Dane, checkpointy i archiwa XAI

W Git są kod, konfiguracja, podsumowania, eksporty aplikacji i wybrane wykresy. Przetworzone dane, wagi oraz pełne historie treningów i ewaluacji są w lokalnych katalogach `data/processed/`, `models/`, `results/experiments/` i `results/large/`. Do odtworzenia raportowanych wyników przywróć wersje danych i artefaktów z odpowiadających im archiwów. Odtworzenie plików przez ponowny trening tworzy nowy przebieg.

- **Dane i modele bazowe.** [Instrukcja EN](docs/Sprint1%20-%20uruchomienie.md) obejmuje SST-2, SNLI i trening baseline'ów. [Instrukcja PL](docs/PL%20-%20przygotowanie%20danych.md) opisuje przypięte rewizje PolEmo2.0-IN i CDSC-E oraz kierunek par CDSC-E. W SST-2 podział grupuje identyczne teksty. Wykonany audyt pochodzenia fraz wykazał wspólne zdania źródłowe train/val; szczegóły i ograniczenia opisują kontrole metodologiczne poniżej.
- **BiLSTM i Transformery.** [Trening i odbiór BiLSTM](docs/Etap3%20-%20trwaly%20postep%20treningow%20BiLSTM.md) oraz [trening i odbiór Transformerów](docs/Etap3%20-%20trening%20transformerow%20Colab.md) opisują archiwa wag i dowody importu. Dla demonstracji przywróć checkpointy do ścieżek z rejestru `app.models`.
- **Wyniki XAI.** [Instrukcja ewaluacji i wznawiania na Colabie](docs/Etap3%20-%20ewaluacja%20XAI%20Colab.md) opisuje paczki i [notebook 09](notebooks/09_colab_xai_drive_resume.ipynb). Do analiz lokalnych potrzebne są wersjonowane próby `data/processed/xai/full_v1/<dataset>` i publikacje XAI w układzie wskazanym przez `results/*_xai_import_verification.json`.

Starsze wyniki i ich odtwarzanie opisują [materiały EN](docs/Sprint1%20-%20uruchomienie.md#odtwarzalność-i-interpretacja-wyników) i [analizy PL](docs/PL%20-%20analizy.md). Kolejne etapy dokumentuje [plan realizacji](docs/Plan%20realizacji.md). Notebooki Colab: [09](notebooks/09_colab_xai_drive_resume.ipynb) (XAI), [10](notebooks/10_colab_transformer_ig_audit.ipynb) (audyt IG), [11](notebooks/11_colab_h1_convergence.ipynb) (H1).

## Odtworzenie analiz ze spotkania 4

Polecenia wykonuj z katalogu głównego. Identyfikatory zbiorów to `sst2`, `snli`, `polemo2` i `cdsc_e`. Gotowe podsumowania pozwalają sprawdzić liczby z raportu bez uruchamiania eksperymentów.

**H1 - ablacje IG.** Wymagane są `train.parquet` i `test.parquet` dla czterech zbiorów oraz ich checkpointy z seedem 42. To 96 wejść testowych (po osiem na klasę) i 11 ustawień IG. Skrypty liczą atrybucje na CPU. Wynik zbiorczy to [`transformer_ig_test_ablations.json`](results/transformer_ig_test_ablations.json).

```bash
(
  set -e
  for dataset in sst2 snli polemo2 cdsc_e; do
    uv run python -m scripts.evaluate_transformer_ig_ablations --dataset "$dataset" --split test --per-class 8
  done
  uv run python -m scripts.export_web_ig_ablations --test-summary
)
```

**H2 - rollout i surowa uwaga.** Wymagane są publikacje XAI, wspólne próby SST-2 i SNLI oraz sześć checkpointów DistilBERT (seedy 42, 43 i 44 dla obu zadań). Skrypt wylicza surową uwagę i sprawdza odtworzony rollout. Wynik zbiorczy to [`attention_agreement.json`](results/attention_agreement.json).

```bash
uv run python -m scripts.evaluate_attention_agreement
```

**H3 - diagnostyka perturbacji.** Wymagane są `train.parquet`, wspólne próby i publikacje XAI wszystkich czterech zbiorów. Skrypt odtwarza perturbowane wejścia oraz mierzy ich nietypowość leksykalną modelem bigramowym. Zapisane zmiany prawdopodobieństwa pochodzą z publikacji XAI. Wynik zbiorczy to [`perturbation_shift.json`](results/perturbation_shift.json).

```bash
uv run python -m scripts.evaluate_perturbation_shift
```

**H4 - perturbacja przesłanki i hipotezy.** Wymagane są próby i publikacje XAI SNLI oraz CDSC-E, a także dwa checkpointy z seedem 42. Skrypt liczy reakcję modelu na zmianę jednego segmentu przy tej samej liczbie słów. Wynik zbiorczy to [`nli_segment_perturbation.json`](results/nli_segment_perturbation.json). Wcześniejsze porównania z podmianą całej przesłanki i modelem widzącym tylko hipotezę, a także odtworzenie e-SNLI, opisują [notatki eksperymentalne](docs/Spotkanie4%20-%20start%20ewaluacji.md).

```bash
uv run python -m scripts.evaluate_nli_segment_perturbation
```

Szczegółowe wyniki wszystkich tych przebiegów trafiają do `results/large/`. Eksport `--test-summary` zapisuje podsumowanie H1 do `results/`. Zakładka **Ablacje** korzysta z osobnego eksportu walidacyjnego.

## Kontrole metodologiczne

[Domknięcie H1, H2 i e-SNLI](docs/H1%20-%20kontrola%20zbieznosci%20i%20domkniecie%20H2%20eSNLI.md) opisuje wykonane powtórzenia H1/H2/e-SNLI oraz [notebook 11](notebooks/11_colab_h1_convergence.ipynb) odtwarzający kontrasty H1 na GPU. Wyniki wszystkich kontroli zostały odebrane i uwzględnione w raporcie, z jawną selekcją numeryczną i ograniczeniami.

[Wyniki kontroli i instrukcja Colaba](docs/Korekty%20metodologiczne%20-%20IG%20i%20kontrole.md) opisują korektę długości H4, audyt fraz SST-2 i diagnostykę historycznego IG. Notebook [10](notebooks/10_colab_transformer_ig_audit.ipynb) przygotowano do pełnej kontroli zbieżności IG na GPU. Pełne przeliczenie GPU ukończono i zweryfikowano: wyniki kontroli numerycznej, porównania skal oraz H4 na zaakceptowanych podzbiorach zawiera raport. Wykluczenia są systematyczne, więc nowe porównania nie reprezentują automatycznie pełnych kohort.

## Kompilacja materiałów

Zapisane figury wystarczą do kompilacji raportu i prezentacji. Uruchom z katalogu głównego repozytorium.

```bash
mkdir -p output/pdf
(cd report && tectonic --outdir ../output/pdf main.tex)
(cd report/prezentacje/spotkanie4 && tectonic spotkanie4.tex)
```

Raport powstaje w `output/pdf/main.pdf`. Druga komenda przebudowuje zapisany PDF prezentacji. [README prezentacji](report/prezentacje/spotkanie4/README.md) wskazuje źródła liczb i zależności potrzebne do odtworzenia figur.

## Struktura i kontrola zmian

- `common/`, `data_io/`, `configs/` - interfejsy, dane, protokoły i konfiguracja
- `baselines/`, `neural/` - trening i predykcje modeli
- `explain/`, `eval/`, `scripts/` - atrybucje, metryki, eksperymenty i eksporty
- `api/`, `web/` - backend i frontend demonstracji
- `tests/`, `docs/`, `notebooks/`, `report/` - testy, instrukcje, notebooki i materiały

```bash
uv run pytest -q
uv run ruff check .
(cd web && npm test && npm run build)
```

Docstringi Pythona stosują styl Google. Typy pozostają w adnotacjach funkcji. Notebooki można sprawdzić oddzielnie poleceniem `uv run ruff check notebooks/*.ipynb --select D101,D102,D103,D2,D3,D4`.
