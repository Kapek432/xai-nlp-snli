# XAI w NLP: porównanie metod i artefakty SNLI

Projekt ze Studio Projektowego: lokalne metody wyjaśnialności (Integrated Gradients, LIME, SHAP, attention rollout) na SST-2 i SNLI, z analizą artefaktów hipotezy.

Wymagania: **Python 3.11+**, [uv](https://github.com/astral-sh/uv).

## Szybki start

```bash
cd StudioProjektowe/Projekt
uv sync --group dev --python 3.12
uv run pytest
# jeśli pobieranie modeli z HF wisi, wyłącz Xet:
# export HF_HUB_DISABLE_XET=1
uv run jupyter notebook notebooks/00_prototype.ipynb
```

Prototyp (Sprint 0) preferuje lokalny checkpoint `models/hf/distilbert-sst2` (poza gitem), a gdy go brak — Hub: `distilbert-base-uncased-finetuned-sst-2-english`. Wyjaśnia kilka zdań przez Captum IG oraz LIME i mierzy czas.

Python: **3.11–3.13** (pin w `pyproject.toml`; rekomendowane 3.12).

Po review z 2026-10-17 zmienił się podział SST-2 i kodowanie nowych modeli BiLSTM.
Dotychczasowe wyniki pozostają historyczne; nowe treningi wymagają ponownego
przygotowania danych. Instrukcja migracji i opis historii eksperymentów:
[`docs/Poprawki po review - odtwarzalnosc.md`](docs/Poprawki%20po%20review%20-%20odtwarzalnosc.md).

## Struktura

```
configs/          # config.yaml (ziarna, ścieżki, hiperparametry)
common/           # interfejs modelu, agregacja podsłów, seed
baselines/        # TF-IDF + LR
neural/           # BiLSTM (scratch; GloVe/B później)
api/              # FastAPI: modele, wyjaśnienia, wyniki, flagi etapów
web/              # aplikacja React (Vite + TS + Tailwind + shadcn/ui)
explain/          # metody XAI (szkielety → pełna logika w Sprint 3)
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
# albo: latexmk -pdf main.tex
```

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
Każdy nowy trening/tuning zachowuje też pełny przebieg w `results/runs/<run_id>/`
(manifest, kod źródłowy, wyniki i checkpointy). Nowe metryki i modele zawierają `run_id`.
Outline: [`docs/Spotkanie2 - outline.md`](docs/Spotkanie2%20-%20outline.md).

## Plan

Szczegółowy plan sprintów: [`docs/Plan realizacji.md`](docs/Plan%20realizacji.md).

Git root leży wyżej (`Semestr4/`); ten katalog to treść projektu.
