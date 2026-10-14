# Spotkanie 2 — zarys prezentacji (brudno)

**Format docelowy:** LaTeX, szablon AGH.  
**Ten plik:** roboczy spis slajdów + bullet’y (nie finalny tekst).  
**Źródła liczb/figur:** `notebooks/01_sprint1_presentation.ipynb`, `results/figures/`, `docs/Synteza - spotkanie 2.md`.

Orientacyjnie **~22–26 slajdów** (Etap 2: lit + dane + TF-IDF + BiLSTM + demo + plan).  
Czas mówiony: ~15–20 min + Q&A.

---

## Blok A — wejście

### 1. Slajd tytułowy
- Tytuł roboczy: *Wyjaśnialność sieci neuronowych w NLP: porównanie metod XAI i artefakty w SNLI*
- Autorzy, przedmiot, data, AGH
- Ewentualnie: „Spotkanie 2 / Etap 2 — Fundament”

### 2. Spis treści
1. Cel i pytania badawcze (krótko)
2. Literatura → decyzje
3. Dane
4. Modele: TF-IDF+LR
5. Modele: BiLSTM
6. Porównanie wyników
7. Demo
8. Plan na kolejny etap

*(Opcjonalnie slajd 2b: przypomnienie RQ1–RQ3 + mapowanie na Etap 2 — 3 bullet’y, bez literówki.)*

---

## Blok B — literatura (slajdy 3–8)

Cel bloku: nie „recenzja papierów”, tylko **co wzięliśmy do projektu**.

### 3. XAI lokalne vs globalne
- Przeglądy globalne ≠ nasz cel
- My: metody **lokalne** (IG, LIME, SHAP, attention) → da się mierzyć wierność na przykładach
- Źródło: synteza §1

### 4. Jak oceniać wyjaśnienia (ERASER)
- Comprehensiveness / sufficiency — jedna linijka definicji + ikona „usuń ważne słowa”
- Pułapka: usuwanie → OOD; stąd **dwie strategie** (`delete` | `mask`) + baselines (random, occlusion)
- Wpływ: metryki już zapisane w decyzjach; pełna ewaluacja w Etapie 3

### 5. Artefakty hipotezy w NLI
- Gururangan / Poliak: hyp-only ~67–69% w literaturze
- Schematy adnotacji (negacje, ogólniejsze słowa…)
- Wpływ: **mamy hyp-only baseline**; później $M_H$ + test interwencyjny (RQ3)

### 6. Attention ≠ wyjaśnienie
- Jain & Wallace vs Wiegreffe & Pinter — 2 zdania
- U nas: attention rollout = tani punkt odniesienia (transformer), nie „złoty standard”

### 7. Co z literatury wynika dla Etapu 2 (most)
Tabela 1:1 „literatura → nasza decyzja”:

| Literatura | Decyzja w projekcie |
| --- | --- |
| Lokalne XAI + faithfulness | SST-2 + SNLI; comp/suff później |
| Hyp-only bias | Baseline tylko hipoteza |
| Liniowy model = GT atrybucji | TF-IDF+LR + importance = $w \times x_{\mathrm{tfidf}}$ |
| e-SNLI highlights | Dodatek: zgodność z highlights |

### 8. Decyzje metodologiczne (freeze na #2)
- NLI: perturbacje **obu** zdań (ablacja: sama H)
- IG baseline: `[PAD]`
- Faithfulness: `delete` **i** `mask`
- Model średni: **BiLSTM** (CNN awaryjnie)
- Dodatek: **e-SNLI**

---

## Blok C — dane (slajdy 9–12)

### 9. Zadania i zbiory — overview
- SST-2 (sentyment, 2 klasy) + SNLI (NLI, 3 klasy) + e-SNLI (highlights)
- Dlaczego te dwa: porównanie XAI × typy inputu (1 zdanie vs para)

### 10. Podziały i liczby
Tabela (jak w outline):

| Zbiór | Train | Val | Test | Uwagi |
| --- | --- | --- | --- | --- |
| SST-2 | 60 614 | 6 735 | 872 (= GLUE val) | test GLUE bez etykiet |
| SNLI | 50 000 subset | 9 842 | 9 824 | + explain 1 000 |

Figura: `results/figures/` — stacked bars rozkładu klas (z notebooka).

### 11. Przykłady z danych
- 2–3 zdania SST-2 (pos / neg / trudne)
- 1–2 pary SNLI (entailment / contradiction) — krótko, czytelnie
- *(bez ściany tekstu)*

### 12. e-SNLI / dodatek
- Highlights dostępne (`premise_evidence_span`, `hypothesis_evidence_span`)
- Na #2: tylko informacja „mamy”; porównanie z metodami XAI = później

---

## Blok D — TF-IDF + LR (slajdy 13–16)

### 13. Przypomnienie: TF-IDF
- Bag-of-words / n-gramy → waga = częstość × rzadkość w korpusie
- U nas: unigrami+bigramy, `max_features`, lekki grid na val

### 14. Przypomnienie: regresja logistyczna
- Liniowy klasyfikator na wektorze cech; $P(y\mid x)=\sigma(w^\top x+b)$
- Dlaczego w projekcie: **dokładna** atrybucja cech (RQ2 ground truth)

### 15. Importance = współczynnik × TF-IDF
- Wzór / schemat: $\mathrm{imp}_j = w_{c,j}\cdot x_j$ dla przewidzianej klasy $c$
- Zielony / czerwony = wspiera / przeciw
- Figura z notebooka: przykład SST-2 lub hyp-only top coeffs

### 16. Wyniki TF-IDF+LR (+ hyp-only)
| Model | Test acc |
| --- | --- |
| SST-2 | **0.821** |
| SNLI para | **0.620** |
| SNLI hyp-only | **0.627** |

Wniosek na slajdzie: **hyp-only ≈ para** → sygnał artefaktów już na fundamencie.  
Figura: `baseline_test_accuracy.png`, `snli_pair_vs_hypothesis.png`.

---

## Blok E — BiLSTM (slajdy 17–20)

### 17. Architektura (przypomnienie)
- Embedding → BiLSTM → masked mean pool → Linear
- Poziom „średni” między bag-of-words a DistilBERT

### 18. Kodowanie par SNLI — wariant A
- Jedna sekwencja: `premise <sep> hypothesis`
- Dlaczego A teraz: zgodne z harmonogramem, prostszy pipeline pod IG/LIME
- **Rozszerzenie później:** wariant B (dwa enkodery) + porównanie

### 19. Embeddingi
- S1b: **scratch** (`nn.Embedding` od zera, słownik z train)
- **Rozszerzenie później:** GloVe/fastText + fine-tune
- Hparams w skrócie: dim 100, hidden 128, 1 warstwa, early stopping

### 20. Wyniki BiLSTM (same liczby, bez big porównania)
| Task | Val | Test |
| --- | --- | --- |
| SST-2 | 0.919 | 0.826 |
| SNLI | 0.630 | 0.622 |

Figura: `bilstm_splits_bars.png` (widać overfitting na train SST-2 — warto 1 zdanie komentarza).

---

## Blok F — porównanie + wnioski (slajdy 21–23)

### 21. TF-IDF vs BiLSTM — wykres
Figura główna: `tfidf_vs_bilstm_accuracy.png` (+ ewentualnie `bilstm_vs_tfidf_delta.png`).

### 22. Wnioski z fundamentu
- SST-2: BiLSTM lekko > TF-IDF na teście; wyraźniej na val
- SNLI: remis przy scratch + 50k — oczekiwane; poprawa przez GloVe / B / DistilBERT
- Hyp-only: artefakty widać **bez** głębokiego modelu
- Etap 2 domknięty: lit + dane + 2 rodziny modeli + proste wyjaśnienie liniowe

### 23. Decyzje „freeze” + co świadomie odkładamy
- Odłożone: GloVe, bi-encoder B, DistilBERT, pełne XAI
- Zostaje na slajdzie jako most do Etapu 3

---

## Blok G — demo (slajd 24)

### 24. Demo UI (Streamlit)
- Live lub 1–2 screenshoty + „przejdziemy na żywo”
- Co pokazać (90 s):
  1. SST-2: zdanie → predykcja + top cechy
  2. SNLI para vs hyp-only: ta sama para → porównać decyzje
- Komenda: `uv run streamlit run demo/streamlit_baselines.py`
- Uwaga na slajdzie: demo = **TF-IDF**; BiLSTM w UI później

---

## Blok H — dalej (slajdy 25–26)

### 25. Plan na kolejny etap (po #2)
Zgodnie z planem 3.1 / Etap 3 start:
1. **DistilBERT** (SST-2 + SNLI) + `predict_proba`
2. BiLSTM: **GloVe** + wariant **B** (porównania)
3. Potem (S3): IG (own+Captum), LIME, SHAP, attention + pierwsze comp/suff

### 26. Podsumowanie / pytania
- 3 bullet’y „co mamy dziś”
- „Pytania?”

---

## Mapa figur → slajdy

| Plik | Slajd(y) |
| --- | --- |
| rozkład klas (SST-2 / SNLI) | 10 |
| `baseline_test_accuracy.png` | 16 |
| `snli_pair_vs_hypothesis.png` | 16 |
| `snli_hyponly_top_coefficients.png` | 15–16 |
| `sst2_example_feature_attributions.png` | 15 |
| `bilstm_splits_bars.png` | 20 |
| `tfidf_vs_bilstm_accuracy.png` | 21 |
| `bilstm_vs_tfidf_delta.png` | 21 |
| screenshot Streamlit | 24 |

---

## Otwarte do ustalenia (przed LaTeX)

1. **Czas:** ścisnąć lit do 4 slajdów (3–6) czy zostawić 6 (3–8)?
2. **Demo:** na żywo vs tylko screenshoty (zależnie od sali / Wi‑Fi)?
3. **Język slajdów:** PL (jak ten zarys) czy mix PL+EN terminy?
4. Czy slajd „Cel / RQ” osobno po spisie, czy RQ tylko w tytule + takeaway?

Gdy ustalisz 1–4, można z tego zrobić szkielet `.tex` pod szablon AGH (ramki `\section` / `\begin{frame}`).
