# XAI w NLP: porównanie metod i artefakty SNLI

Projekt z przedmiotu Studio Projektowego: lokalne metody wyjaśnialności (Integrated Gradients, LIME, SHAP, attention rollout) na SST-2 i SNLI na językach angielskim, oraz osobne dane na językach polskim, z analizą artefaktów hipotezy.

Repozytorium: [Kapek432/xai-nlp-snli](https://github.com/Kapek432/xai-nlp-snli)

Wymagania: **Python 3.11+**, [uv](https://github.com/astral-sh/uv).

## Szybki start

```bash
git clone https://github.com/Kapek432/xai-nlp-snli.git
cd xai-nlp-snli
uv sync --group dev --python 3.12
uv run pytest
# jeśli pobieranie modeli z HF wisi, wyłącz Xet:
# export HF_HUB_DISABLE_XET=1
uv run jupyter notebook notebooks/00_prototype.ipynb
```

Prototyp (Sprint 0) preferuje lokalny checkpoint `models/hf/distilbert-sst2` (poza gitem), a gdy go brak — Hub: `distilbert-base-uncased-finetuned-sst-2-english`. Wyjaśnia kilka zdań przez Captum IG oraz LIME i mierzy czas.

Python: **3.11–3.13** (pin w `pyproject.toml`; rekomendowane 3.12).

SST-2 dzielimy grupami identycznych tekstów; sprawdzamy ich rozłączność między train/val/test. Nie jest to audyt rozłączności według źródłowych zdań SST. Historia przebiegów, zgodność checkpointów i odtwarzanie wyników: [`docs/Sprint1 - uruchomienie.md`](docs/Sprint1%20-%20uruchomienie.md#odtwarzalność-i-interpretacja-wyników).

## Struktura

```
configs/          # config.yaml (ziarna, ścieżki, hiperparametry)
common/           # interfejs modelu, agregacja podsłów, seed
baselines/        # TF-IDF + LR
neural/           # BiLSTM (scratch; GloVe/B później)
api/              # FastAPI: modele, wyjaśnienia, wyniki, flagi etapów
web/              # aplikacja React (Vite + TS + Tailwind + shadcn/ui)
explain/          # metody XAI (szkielety -> pełna logika w Sprint 3)
eval/             # wierność, zgoda, stabilność, artefakty
data/             # raw/ i processed/ (poza gitem poza .gitkeep)
models/           # checkpointy (poza gitem)
notebooks/        # prototyp i eksperymenty
results/          # małe CSV w gicie; duże pliki poza gitem
tests/
docs/             # plan, decisions.md, harmonogram
report/           # dokumentacja LaTeX
sandbox/          # notatniki eksploracyjne (poza ścieżką główną)
```

## Raport LaTeX

```bash
cd report
tectonic main.tex
# albo: latexmk -xelatex main.tex
```

## Odtworzenie analiz hipotez H1–H4

Po odtworzeniu sześciu checkpointów DistilBERT z rejestru `app.models`, prób `data/processed/xai/full_v1/{sst2,snli}` i zweryfikowanych publikacji XAI SST-2 oraz SNLI uruchom w katalogu repozytorium:

```bash
uv run python -m scripts.evaluate_attention_agreement
```

Skrypt wyznacza surową uwagę na CPU, weryfikuje rollout i zapisuje podsumowanie w [`results/attention_agreement.json`](results/attention_agreement.json). Wyniki dla poszczególnych wejść trafiają do `results/large/attention_agreement/examples.jsonl`.

Ablacje IG na niezależnej próbie testowej (H1) wymagają lokalnych danych `train.parquet`, `test.parquet` i checkpointów z seedem 42. Diagnostyka perturbacji (H3) oraz porównanie segmentów NLI (H4) korzystają z tych samych zweryfikowanych publikacji XAI co raport.

```bash
for dataset in sst2 snli polemo2 cdsc_e; do
  uv run python -m scripts.evaluate_transformer_ig_ablations --dataset "$dataset" --split test --per-class 8
done
uv run python -m scripts.export_web_ig_ablations --test-summary
uv run python -m scripts.evaluate_perturbation_shift
uv run python -m scripts.evaluate_nli_segment_perturbation
```

Podsumowania są w [`results/transformer_ig_test_ablations.json`](results/transformer_ig_test_ablations.json), [`results/perturbation_shift.json`](results/perturbation_shift.json) i [`results/nli_segment_perturbation.json`](results/nli_segment_perturbation.json). Szczegółowe wyniki trafiają do `results/large/`.

## Dane i baseline’y (Sprint 1)

Pełna instrukcja od zera: [`docs/Sprint1 - uruchomienie.md`](docs/Sprint1%20-%20uruchomienie.md).

```bash
export HF_HUB_DISABLE_XET=1   # gdy pobieranie z Hub wisi
uv run python scripts/prepare_data.py
uv run python scripts/tune_baselines.py    # lekki grid na val
uv run python scripts/train_baselines.py
uv run python scripts/tune_bilstm.py       # lekki grid (lepiej na Colab GPU)
uv run python scripts/train_bilstm.py      # S1b: BiLSTM (scratch + SEP; czyta tuning)
uv run jupyter notebook notebooks/01_sprint1_presentation.ipynb
```

## Aplikacja (React + FastAPI)

Pełna aplikacja od Etapu 2: funkcje z kolejnych etapów są widoczne jako atrapy z nakładką „Dostępne w Etapie X” i odblokowywane w sekcji `app.features` w `configs/config.yaml`. Wymaga zapisanych modeli (`train_baselines.py`, `train_bilstm.py`) i Node.js 20+.

```bash
uv run uvicorn api.main:app --reload          # terminal 1: API (127.0.0.1:8000)
cd web && npm install && npm run dev          # terminal 2: http://localhost:5173
```

Wyniki: `results/baseline_metrics.csv`, `bilstm_metrics.csv`, `baseline_explanations.json`.  
Każdy nowy trening/tuning zachowuje też pełny przebieg w `results/runs/<run_id>/` (manifest, kod źródłowy, wyniki i checkpointy). Nowe metryki i modele zawierają `run_id`. Outline: [`docs/Spotkanie2 - outline.md`](docs/Spotkanie2%20-%20outline.md).

## Plan

Szczegółowy plan sprintów: [`docs/Plan realizacji.md`](docs/Plan%20realizacji.md).

Rozszerzenie EN/PL: [plan i harmonogram](docs/Plan%20rozszerzenia%20PL.md). Wdrożone: przygotowanie PolEmo2.0-IN/CDSC-E, trening TF-IDF PL (w tym NLI tylko hipotezy), wybór języka/datasetu w UI i osobne wyniki z macro-F1. [Instrukcja danych i treningu PL](docs/PL%20-%20przygotowanie%20danych.md) opisuje przypięcie rewizji i audyt kierunku CDSC-E. [Pierwsze wyniki](docs/PL%20-%20wyniki%20TF-IDF.md) pochodzą z rzeczywistych runów.

BiLSTM PL: [notebook Colab GPU](notebooks/03_colab_train_polish_bilstm.ipynb) i [instrukcja eksportu/importu](docs/PL%20-%20BiLSTM%20Colab.md). Pełne wyniki GPU zostały zaimportowane i zweryfikowane; [zestawienie BiLSTM PL](docs/PL%20-%20wyniki%20BiLSTM.md). Raport i harmonogram używają fontspec (Tectonic lub XeLaTeX).

Checkpointy (`models/`), przetworzone dane (`data/processed/`), figury i pełne przebiegi (`results/figures/`, `results/runs/`) są poza gitem — po klonie odtwórz je skryptami albo skopiuj z lokalnej kopii roboczej. Manifesty starych runów mogą jeszcze zawierać bezwzględne ścieżki z poprzedniego monorepo; nie wpływają na nowe przebiegi.

Analizy EN odtwarza `uv run python scripts/analyze_english.py`: sprawdza metryki istniejących checkpointów, tworzy macierze pomyłek, metryki większościowe i wykresy analogiczne do PL. Galeria EN/PL pokazuje wspólny zestaw analiz bez krzywych kolejnych epok; porównania train/val/test pozostają dostępne. Manifest: `results/english_analysis_run.json`.

Analizy PL odtwarza `uv run python scripts/analyze_polish.py`: rozkłady klas, metryki, cechy LR, para vs hipoteza, macierze pomyłek i historia BiLSTM. Skrypt korzysta z zapisanych danych/modeli i nie uruchamia treningu. Wykresy pojawiają się w Wynikach po wyborze języka i datasetu. [Opis analiz PL](docs/PL%20-%20analizy.md) obejmuje odtworzenie i interpretację wykresów.

## Styl docstringów

Docstringi Pythona zapisujemy w stylu Google: krótki opis zakończony kropką, a w razie potrzeby sekcje `Args:`, `Returns:`, `Raises:` i `Attributes:`. Opisujemy znaczenie argumentów i wyników; typy pozostają w adnotacjach funkcji. Zachowujemy język istniejącego opisu. Proste właściwości mogą mieć docstring jednowierszowy; funkcje z argumentami powinny opisywać je w `Args:`. Dla szkieletów jawnie dokumentujemy `NotImplementedError`.

Ruff sprawdza styl Google oraz obecność docstringów publicznych klas, metod i funkcji. Testy nie wymagają docstringów, ponieważ ich nazwy opisują sprawdzany warunek. Notebooki pozostają poza domyślnym lintowaniem całego kodu; ich docstringi sprawdzamy osobnym poleceniem. TypeScript korzysta z JSDoc.

```bash
uv run ruff check .
uv run ruff check notebooks/*.ipynb --select D101,D102,D103,D2,D3,D4
```
