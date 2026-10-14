# Spotkanie 2 — outline slajdów

Zgodnie z **Harmonogram Etap 2 (Fundament)**.

Źródła: `results/baseline_*.csv/json`, `results/bilstm_*.csv/json`, `data/processed/*/summary.json`.  
Notebook: `notebooks/01_sprint1_presentation.ipynb` · Demo UI: `demo/streamlit_baselines.py`.

## 1. Cel projektu (przypomnienie, 1 slajd)

- RQ1 wierność metod XAI · RQ2 poprawność implementacji · RQ3 artefakty hipotezy w SNLI

## 2. Stan wiedzy (1–2 slajdy)

- Lokalne vs globalne XAI
- ERASER: comprehensiveness / sufficiency + ograniczenia usuwania słów
- Artefakty NLI (Gururangan / Poliak) + hyp-only ~67–69% w literaturze
- Attention ≠ automatycznie wyjaśnienie
- Szczegóły: `docs/Synteza - spotkanie 2.md`

## 3. Dane i podziały

| Zbiór | Train | Val | Test | Uwagi |
| --- | --- | --- | --- | --- |
| SST-2 | 60 614 | 6 735 (z train) | 872 (= GLUE val) | etykiety test GLUE ukryte |
| SNLI | 50 000 (subset) | 9 842 | 9 824 + explain 1 000 | drop `label=-1` |

## 4. Baseline’y TF-IDF + LR

Po tuningu na val:

| Model | Split | Accuracy | F1 macro |
| --- | --- | --- | --- |
| SST-2 TF-IDF+LR | test | **0.821** | 0.820 |
| SNLI para (P+H) | test | **0.620** | 0.620 |
| SNLI **tylko hipoteza** | test | **0.627** | 0.626 |

Wniosek: hyp-only ≈ para TF-IDF → mocny sygnał artefaktów.

## 5. BiLSTM (Etap 2 — S1b)

Scratch embeddings, NLI = jedna sekwencja z `<sep>` (wariant A). Checkpointy: `models/bilstm/`.

| Model | Task | Val acc | Test acc | vs TF-IDF test |
| --- | --- | --- | --- | --- |
| BiLSTM | SST-2 | **0.919** | **0.826** | +0.5 pp (TF-IDF 0.821) |
| BiLSTM | SNLI | **0.630** | **0.622** | ≈ TF-IDF 0.620 |

Uwagi na slajd: SST-2 — wyraźny skok na val, lekki na test; SNLI — remis z TF-IDF przy 50k + scratch (GloVe / bi-encoder B w kolejnym sprincie).

## 6. Wyjaśnienie z wag (RQ2 ground truth)

- Atrybucja = współczynnik × TF-IDF
- Przykłady + top współczynniki hyp-only
- Demo: Streamlit (baseline) / notebook

## 7. Decyzje metodologiczne

- NLI: perturbacje **obu** zdań
- IG baseline: `[PAD]`
- Faithfulness: `delete` i `mask`
- Model średni: **BiLSTM** (CNN awaryjnie); NLI = **A** (`<sep>`)
- Embeddingi S1b: **scratch**; GloVe + bi-encoder **B** → kolejny sprint
- Dodatek: **e-SNLI** (`niurl/eraser_esnli`)

## 8. Następne kroki (po #2 = Etap 3)

- Fine-tune DistilBERT
- BiLSTM: GloVe/fastText + wariant B (dwa enkodery) — porównanie
- Metody XAI (IG own+Captum, LIME, SHAP, attention) + wierność
