# Sprint 1 — uruchomienie od zera

Checklist od czystego klonu do metryk baseline’ów i notebooka na spotkanie 2.

## Wymagania

- Python 3.12 (pin w `.python-version`)
- [uv](https://github.com/astral-sh/uv)
- sieć (pierwsze pobranie SST-2 / SNLI z Hugging Face)

## 1. Środowisko

```bash
cd StudioProjektowe/Projekt
uv sync --group dev --python 3.12
uv run pytest -q
```

Jeśli pobieranie z HF wisi:

```bash
export HF_HUB_DISABLE_XET=1
```

## 2. Dane (podziały)

```bash
uv run python scripts/prepare_data.py
```

Powstaje:

- `data/processed/sst2/{train,val,test}.parquet` + `summary.json`
- `data/processed/snli/{train,val,test,test_explain}.parquet` + `summary.json`
- `data/processed/esnli_highlights.json` (czy są zaznaczenia słów)

## 3. (Opcjonalnie) lekki tuning TF-IDF + LR

Grid z `configs/config.yaml` → `baselines.tuning` (parametry `C`, `ngram_range`, `max_features`), wybór po **accuracy na val**.

```bash
uv run python scripts/tune_baselines.py
```

Zapis: `results/baseline_tuning.json` (best params per model).

## 4. Trening baseline’ów + wyjaśnienia z wag

Jeśli istnieje `results/baseline_tuning.json`, trening używa najlepszych hiperparametrów; inaczej wartości domyślne z configu.

```bash
uv run python scripts/train_baselines.py
```

Powstaje:

- `models/baselines/*.joblib` (poza gitem)
- `results/baseline_metrics.csv`
- `results/baseline_explanations.json` (curated + losowe z testu)

Przykłady do wyjaśnień: sekcja `baselines.examples` w `configs/config.yaml`.

### Analiza cech per klasa (slajdy)

```bash
uv run python scripts/analyze_baseline_features.py
```

Zapis: `results/feature_importance_analysis.json`, `feature_importance_top.csv`,  
figury `results/figures/sst2_class_features_*.png`, `snli_hyponly_class_features_*.png`, `snli_pair_segment_weight_share.png`.

## 4b. Trening BiLSTM (S1b)

Scratch embeddings; SNLI = jedna sekwencja z `<sep>`. Hiperparametry: `bilstm:` w configu.

### (Zalecane) lekki tuning na Colabie / GPU

Grid: `embed_dim × hidden_size × lr × dropout` (16 trialów / task, 4 epoki w searchu) — `bilstm.tuning` w configu.

```bash
# lokalnie z GPU albo w Colabie (notebook poniżej):
uv run python scripts/tune_bilstm.py --tasks sst2,snli
```

Notebook Colab: `notebooks/02_colab_tune_bilstm.ipynb`  
Zapis: `results/bilstm_tuning.json`.

### Pełny trening (po tuningu wczyta best params)

```bash
uv run python scripts/train_bilstm.py
```

Powstaje:

- `models/bilstm/{sst2,snli}.pt`
- `results/bilstm_metrics.csv`
- `results/bilstm_hparams.json` (`source: tuning` jeśli był JSON)

Orientacyjnie: tuning na T4 — rzędu godzinę na obie taski; sam retrain lokalnie CPU/MPS ~20–30 min.

## 5. Notebook na prezentację

```bash
uv run jupyter notebook notebooks/01_sprint1_presentation.ipynb
```

Notebook **nie trenuje** modeli od zera — ładuje zapisane artefakty (szybkie demo na zajęciach).

## 5b. Aplikacja (React + FastAPI)

Wymaga wcześniej kroku 4 (zapisane `models/baselines/*.joblib` i `models/bilstm/*.pt`). Brakujący model jest w aplikacji oznaczony jako „brak checkpointu”. Frontend wymaga Node.js 20+.

Dwa terminale z katalogu projektu:

```bash
uv run uvicorn api.main:app --reload          # API na http://127.0.0.1:8000
cd web && npm install && npm run dev          # aplikacja na http://localhost:5173
```

Na Etapie 2 działają: Eksplorator (TF-IDF + LR z wyjaśnieniem z wag i podświetleniem, BiLSTM z predykcją), Wyniki modeli, para vs tylko hipoteza (strona Artefakty) i Postęp. Widoki kolejnych etapów są widoczne jako atrapy z nakładką „Dostępne w Etapie X”. Statusy funkcji ustawia sekcja `app.features` w `configs/config.yaml`.

## 6. Materiały na spotkanie 2

- Outline slajdów: `docs/Spotkanie2 - outline.md`
- Synteza literatury: `docs/Synteza - spotkanie 2.md`
- Decyzje: `docs/decisions.md`

## Typowy czas (orientacyjnie, CPU)

| Krok | Czas |
| --- | --- |
| `prepare_data` | kilka–kilkanaście minut (głównie download) |
| `tune_baselines` | ~10–30 min (zależnie od gridu i SNLI 50k) |
| `train_baselines` | kilka minut |
| `train_bilstm` | ~20–30 min (CPU/MPS) |
| notebook | sekundy–minuty (inference) |
