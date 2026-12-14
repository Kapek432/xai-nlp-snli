# Dane i trening od zera

Jak pozyskać splity i wytrenować modele lokalnie. Aplikacja i komendy H1–H4: [README](../README.md). Indeks odtwarzania: [REPRODUCTION.md](REPRODUCTION.md).

Wymagania: Python 3.12, [uv](https://github.com/astral-sh/uv), sieć (Hugging Face). Przy problemach z HF: `export HF_HUB_DISABLE_XET=1`.

```bash
uv sync --locked --group dev --python 3.12
```

## Angielski (SST-2, SNLI, e-SNLI)

```bash
uv run python scripts/prepare_data.py
```

Powstaje `data/processed/{sst2,snli}/` (parquet + `summary.json`) oraz `data/processed/esnli_highlights.json`.

Opcjonalny tuning i trening TF-IDF + LR:

```bash
uv run python scripts/tune_baselines.py      # results/baseline_tuning.json
uv run python scripts/train_baselines.py     # models/baselines/*.joblib, results/baseline_metrics.csv
uv run python scripts/analyze_baseline_features.py
```

BiLSTM (scratch embeddings; SNLI jako jedna sekwencja z `<sep>`):

```bash
uv run python scripts/tune_bilstm.py --tasks sst2,snli   # GPU zalecane
uv run python scripts/train_bilstm.py                    # models/bilstm/{sst2,snli}.pt
```

Hiperparametry: sekcje `baselines` / `bilstm` w `configs/config.yaml`.

## Polski (PolEmo2.0-IN, CDSC-E)

Adaptery w `common/tasks.py`. Przypięte rewizje HF: PolEmo `9843af31…`, CDSC `3baec930…` (pełne SHA w CLI / configu; gałąź `main` jest odrzucana).

```bash
uv run python scripts/prepare_polish_data.py --dataset polemo2
uv run python scripts/prepare_polish_data.py --dataset cdsc_e --premise-column sentence_B
```

**CDSC-E:** przesłanka = `sentence_B`, hipoteza = `sentence_A` (publikacja: „b entails a”; audyt asymetrycznych par ENTAILMENT na przypiętej rewizji train). Wybór kolumny zapisuje się w `summary.json`; istniejący katalog datasetu nie jest nadpisywany — nowa wersja: `--output …`.

Baseline’y PL:

```bash
uv run python scripts/train_polish_baselines.py --dataset polemo2
uv run python scripts/train_polish_baselines.py --dataset cdsc_e
```

Checkpointy: `models/baselines/{polemo2,cdsc_e}_*.joblib`. Pełne BiLSTM / Transformery zwykle pochodzą z paczek Colab / `import_ui_assets` (ścieżki w `app.models`).

## Co jest w gicie, a co lokalnie

| W gicie | Lokalnie (poza gitem lub w paczce UI) |
| --- | --- |
| kod, config, podsumowania `results/*.csv|json`, eksporty `web/public/` | `data/processed/`, `models/`, `results/large/`, `results/experiments/` |

Ponowne przygotowanie danych lub trening tworzy nowy przebieg; raportowane liczby wymagają historycznych artefaktów wskazanych przez rejestry `results/{dataset}_xai_import_verification.json`.
