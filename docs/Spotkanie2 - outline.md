# Spotkanie 2 — outline slajdów

Zgodnie z **Harmonogram Etap 2 (Fundament)**.

Źródła: `results/baseline_*.csv/json`, `results/bilstm_*.csv/json`, `data/processed/*/summary.json`.  
Notebook: `notebooks/01_sprint1_presentation.ipynb` · Aplikacja: `api/` (FastAPI) + `web/` (React).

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

Scratch embeddings, NLI = jedna sekwencja z `<sep>` (wariant A). Po lekkim gridzie (Colab GPU) + retrain 12 epok. Checkpointy: `models/bilstm/`.

Best hparams (`results/bilstm_tuning.json` / `bilstm_hparams.json`):

| Task | embed | hidden | lr | dropout |
| --- | --- | --- | --- | --- |
| SST-2 | 200 | 128 | 0.001 | 0.2 |
| SNLI | 200 | 256 | 0.001 | 0.5 |

| Model | Task | Val acc | Test acc | vs TF-IDF test |
| --- | --- | --- | --- | --- |
| BiLSTM | SST-2 | **0.926** | **0.836** | +1.5 pp (TF-IDF 0.821) |
| BiLSTM | SNLI | **0.637** | **0.626** | +0.6 pp (TF-IDF 0.620) |

Uwagi: SST-2 wyraźnie > TF-IDF; SNLI lekko powyżej TF-IDF przy scratch + 50k (GloVe / bi-encoder B później).

## 6. Wyjaśnienie z wag + analiza cech per klasa (RQ2)

- Atrybucja lokalna = współczynnik × TF-IDF
- **Globalnie:** top cechy wspierające / osłabiające każdą klasę (`feature_importance_analysis.json`)
  - SST-2: positive ← powerful/best/wonderful; negative ← worst/lacks/bad
  - SNLI hyp-only: entailment ← person/people; contradiction ← no/nobody/cat; neutral ← for/tall/sad
  - SNLI para: **najsilniejsze wagi ≈ same z hipotezy** (top-50)
- Aplikacja: Eksplorator (wyjaśnienie z wag) i Artefakty SNLI (para vs hyp-only) / notebook §6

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
- Aplikacja: odblokowanie DistilBERT, metod XAI i porównania metod (funkcje Etapu 3)
