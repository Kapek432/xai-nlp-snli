
## Aktualizacja EN/PL — 19.10.2026

Prezentacja na 26.10.2026 zawiera trzy nowe slajdy: uzasadnienie replikacji PL, dane/modele PL oraz rzeczywiste wyniki TF-IDF. RQ4 dotyczy powtarzalności obserwacji, bez izolowania wpływu języka.

- PolEmo2.0-IN: 4 klasy, 5783/723/722; TF-IDF test accuracy 82,69%, macro-F1 78,61%.
- CDSC-E: B → A, 8000/1000/1000; para 76,0%/51,86%, hipoteza 75,2%/44,08%, majority 74,4%/28,44% (accuracy/macro-F1).
- Seed 42, bez tuningu PL; źródła i run_id w `docs/PL - wyniki TF-IDF.md`. Nie deklarujemy istotności różnic.
- BiLSTM PL: pełne treningi Colab zaimportowane i zweryfikowane 19.10.2026. Test: PolEmo accuracy 77,42%, macro-F1 0,758; CDSC-E 75,70%, 0,604. Seed 42; wybór epoki według walidacji. Szczegóły: [wyniki BiLSTM PL](PL%20-%20wyniki%20BiLSTM.md).
- Limity: PolEmo 256, CDSC 128 tokenów. Długości wybrano na train/val; zachowujemy informację o obcięciu.
- Kolejne spotkania: 09.11 (modele i XAI), 23.11 (oddanie). Porównanie embeddingów scratch/GloVe/fastText i bi-encoder B są obowiązkową częścią kolejnego etapu.
- Pełny zakres kolejnego etapu: cztery osie ablacji, XAI do 1000/250 przykładów, treningi i pełna ewaluacja na 42/43/44 oraz powtórzenia metod losowych 101/102/103. Obecne PL 200/50 i seed 42 to pilotaż.
- Starsze notatki poniżej opisują dotychczasową część EN. Kolejność i aktualny status wyznacza plik `report/prezentacje/spotkanie2/spotkanie2.tex`.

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

SST-2: podział grup identycznych tekstów (`stratified_text_groups_v2`), bez przecieku train/val.

| Zbiór | Train | Val | Test | Uwagi |
| --- | --- | --- | --- | --- |
| SST-2 | 60 610 | 6 739 (z train) | 872 (= GLUE val) | etykiety test GLUE ukryte |
| SNLI | 50 000 (subset) | 9 842 | 9 824 + explain 1 000 | drop `label=-1` |

### Kontrola przecieku — osobny slajd po podziałach

- Dla aktualnych danych: 0 identycznych tekstów SST-2 między każdą parą train/val/test; w SNLI 0 identycznych całych par (P, H).
- Protokół podziału SST-2: grupujemy identyczne teksty i stratyfikujemy grupy bez zmieniania etykiet.
- SST zawiera zdania i frazy z drzew składniowych: różne teksty mogą pochodzić z tego samego zdania. Nie potwierdzono niezależności według zdań źródłowych, więc nie deklarujemy całkowitego braku każdego rodzaju leakage.
- Źródło struktury SST: [Socher et al. (2013), strona Stanford](https://nlp.stanford.edu/sentiment/).

## 4. Baseline’y TF-IDF + LR

Po tuningu na val:

| Model | Split | Accuracy | F1 macro |
| --- | --- | --- | --- |
| SST-2 TF-IDF+LR | test | **0.822** | 0.822 |
| SNLI para (P+H) | test | **0.620** | 0.620 |
| SNLI **tylko hipoteza** | test | **0.627** | 0.626 |

Wniosek: hyp-only ≈ para TF-IDF → sygnał do dalszej analizy artefaktów, bez wniosku przyczynowego o modelu pary.

## 5. BiLSTM (Etap 2 — S1b)

Scratch embeddings, NLI = jedna sekwencja z `<sep>` (wariant A). Po lekkim gridzie (Colab GPU) + retrain do 12 epok z early stoppingiem. Checkpointy: `models/bilstm/`.

Best hparams (`results/bilstm_tuning.json` / `bilstm_hparams.json`):

| Task | embed | hidden | lr | dropout |
| --- | --- | --- | --- | --- |
| SST-2 | 200 | 256 | 0.001 | 0.5 |
| SNLI | 200 | 256 | 0.001 | 0.5 |

| Model | Task | Val acc | Test acc | vs TF-IDF test |
| --- | --- | --- | --- | --- |
| BiLSTM | SST-2 | **0.927** | **0.806** | −1.61 pp (TF-IDF 0.822) |
| BiLSTM | SNLI | **0.637** | **0.626** | +0.55 pp (TF-IDF 0.620) |

Uwagi: na SST-2 BiLSTM ma wyższą walidację, lecz niższą trafność testową od TF-IDF. Na SNLI różnica wynosi +0.55 pp względem modelu pary; hyp-only osiąga 0.627. Jeden przebieg nie rozstrzyga istotności różnic.

## 6. Wyjaśnienie z wag + analiza cech per klasa (RQ2)

- Atrybucja lokalna = współczynnik × TF-IDF
- **Globalnie:** top cechy wspierające / osłabiające każdą klasę (`feature_importance_analysis.json`)
  - SST-2: positive ← good/powerful/fun/entertaining/best; negative ← bad/too/lacks/no/worst
  - SNLI hyp-only: entailment ← person/people; contradiction ← no/nobody/cat; neutral ← for/tall/sad
  - SNLI para: udział H w top-50 |w|: 98–100% zależnie od klasy; to opis wag, nie dowód pomijania P w predykcji
- Aplikacja: Eksplorator (wyjaśnienie z wag) i Artefakty SNLI (para vs hyp-only) / notebook §6

## 7. Decyzje metodologiczne

- NLI: perturbacje **obu** zdań
- IG baseline: `[PAD]`
- Faithfulness: `delete` i `mask`
- Model średni: **BiLSTM** (CNN awaryjnie); NLI = **A** (`<sep>`)
- Embeddingi S1b: **scratch**; porównanie GloVe/fastText i bi-encoder B realizujemy w S2, po spotkaniu 2
- Dodatek: **e-SNLI** (`niurl/eraser_esnli`)

## 8. Następne kroki (po #2 = Etap 3)

- Fine-tune DistilBERT
- BiLSTM PL: checkpointy i metryki zaimportowane; kolejno analiza błędów i XAI
- Metody XAI (IG own+Captum, LIME, SHAP, attention) + wierność
- Aplikacja: odblokowanie DistilBERT, metod XAI i porównania metod (funkcje Etapu 3)


## Pochodzenie aktualnych wyników (2026-10-17)

- Seed: 42. Baseline kod: `b4b536d`; BiLSTM: przeniesiony snapshot tego kodu, trening na Tesla T4.
- Baseline train: `20261017T175206866494Z-baseline_train-ab9222db`.
- BiLSTM train: `20261017T183108918622Z-bilstm_train-e87bd014`.
- BiLSTM SST-2: wykonano 12 epok, wybrano stan z epoki 9; SNLI: 6 epok, stan z epoki 3 (według logu treningu).
- Dokładne wartości testowe: SST-2 TF-IDF 0.8222477064, BiLSTM 0.8061926606; SNLI para TF-IDF 0.6202157980, BiLSTM 0.6257125407, hyp-only 0.6266286645.
- Różnice w pp policzono przed zaokrągleniem.
