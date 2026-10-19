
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

<!-- Wyniki aktualne na 2026-10-17; identyfikatory przebiegów w Spotkanie2 - outline.md. -->
# Spotkanie 2 — zarys prezentacji (brudno)

**Format docelowy:** LaTeX Beamer, motyw AGH.  
**Szkielet `.tex`:** `report/prezentacje/spotkanie2/spotkanie2.tex` (bez logo z `img/` szablonu).  
**Ten plik:** roboczy spis slajdów + bullet’y.  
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
| SST-2 | 60 610 | 6 739 | 872 (= GLUE val) | test GLUE bez etykiet |
| SNLI | 50 000 subset | 9 842 | 9 824 | + explain 1 000 |

Figura: `results/figures/` — stacked bars rozkładu klas (z notebooka).

### Kontrola przecieku (po slajdzie z podziałami)
- Bieżąca kontrola: 0 wspólnych tekstów SST-2 i 0 wspólnych par SNLI między głównymi splitami.
- Protokół podziału: identyczne teksty pozostają w jednym zbiorze; stratyfikujemy grupy tekstów.
- Ograniczenie: SST zawiera pokrewne frazy z drzew zdań; rozłączność według źródłowych zdań nie została potwierdzona.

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
- Figura: lokalny przykład + globalne rankingi z §15b

### 15b. Analiza cech per klasa (porządna)
Źródło: `results/feature_importance_analysis.json` (+ PNG).

**SST-2 (2 slajdy lub 1 z dwoma panelami)**
- Positive — top wsparcia: powerful, remarkable, best, hilarious, wonderful…
- Negative — top wsparcia: worst, lacks, lacking, bad, too…
- Figury: `sst2_class_features_{positive,negative}.png`

**SNLI hyp-only (1–2 slajdy) — artefakty**
- entailment: person, people, something, outdoors, human…
- neutral: for, tall, to, sad, new…
- contradiction: no, cat, nobody, alone, sleeping…
- Figury: `snli_hyponly_class_features_*.png`

**SNLI para (1 slajd) — skąd wagi?**
- Top-50 najsilniejszych |w|: prawie **100% hipoteza**
- Cały słownik |w|: H≈0.56 / P≈0.44 (bardziej zrównoważone)
- Wniosek: silne wagi cech H są przesłanką do analizy artefaktów, nie dowodem pomijania P w poszczególnych decyzjach
- Figura: `snli_pair_segment_weight_share.png`

### 16. Wyniki TF-IDF+LR (+ hyp-only)
| Model | Test acc |
| --- | --- |
| SST-2 | **0.822** |
| SNLI para | **0.620** |
| SNLI hyp-only | **0.627** |

Wniosek na slajdzie: **hyp-only ≈ para** + dominacja wag H w modelu pary → sygnał artefaktów już na fundamencie.  
Figura: `baseline_test_accuracy.png`, `snli_pair_vs_hypothesis.png`.

---

## Blok E — BiLSTM (slajdy 17–20)

### 17. Architektura (przypomnienie)
- Embedding → BiLSTM → masked mean pool → Linear
- Poziom „średni” między bag-of-words a DistilBERT

### 18. Kodowanie par SNLI — wariant A
- Jedna sekwencja: `premise <sep> hypothesis`
- Dlaczego A teraz: zgodne z harmonogramem, prostszy pipeline pod IG/LIME
- **Kolejny etap obowiązkowy:** wariant B (osobne kodowanie przesłanki i hipotezy)

### 19. Embeddingi
- S1b: **scratch** (`nn.Embedding` od zera, słownik z train)
- **Kolejny etap obowiązkowy:** porównanie scratch/GloVe/fastText
- Hparams obu modeli po tuningu: dim 200, hidden 256, dropout 0.5, lr 0.001, 1 warstwa; do 12 epok / patience 3

### 20. Wyniki BiLSTM (po tuningu)
| Task | Val | Test | Best (skrót) |
| --- | --- | --- | --- |
| SST-2 | 0.927 | 0.806 | emb200 / h256 / drop0.5 |
| SNLI | 0.637 | 0.626 | emb200 / h256 / drop0.5 |

Figura: `bilstm_splits_bars.png` (overfit train SST-2 — 1 zdanie komentarza).

---

## Blok F — porównanie + wnioski (slajdy 21–23)

### 21. TF-IDF vs BiLSTM — wykres
Figura główna: `tfidf_vs_bilstm_accuracy.png` (+ ewentualnie `bilstm_vs_tfidf_delta.png`).

### 22. Wnioski z fundamentu
- SST-2: BiLSTM **0.806** vs TF-IDF **0.822** (−1.61 pp); wyższa walidacja BiLSTM nie przekłada się na lepszy test
- SNLI: BiLSTM **0.626** vs para TF-IDF **0.620** (+0.55 pp); hyp-only **0.627**. Pojedynczy przebieg, bez testu istotności; DistilBERT EN i HerBERT PL w kolejnym etapie; GloVe/fastText i bi-encoder B w obowiązkowym kolejnym etapie
- Hyp-only: artefakty widać **bez** głębokiego modelu
- Etap 2 domknięty: lit + dane + 2 rodziny modeli + proste wyjaśnienie liniowe

### 23. Decyzje „freeze” + co świadomie odkładamy
- Kolejny etap: DistilBERT EN, HerBERT PL i pełne XAI; GloVe/fastText i bi-encoder B w obowiązkowym kolejnym etapie
- Zostaje na slajdzie jako most do Etapu 3

---

## Blok G — aplikacja (slajdy 24a–24b)

### 24a. Aplikacja: stan na Etap 2
- Zrzut Eksploratora (`figures/app_explorer.png`) + na żywo, jeśli sala pozwala
- Co pokazać (90 s):
  1. SST-2: zdanie → predykcja + podświetlenie słów z wag TF-IDF + LR
  2. Artefakty SNLI: ta sama para w modelu z parą, tylko z hipotezą i w BiLSTM → porównać decyzje
- Komendy: `uv run uvicorn api.main:app --reload` oraz `npm run dev` w `web/`
- Na żywo: TF-IDF (z wyjaśnieniem), BiLSTM (predykcja), para vs hyp-only, wyniki modeli

### 24b. Aplikacja: mapa postępu
- Zrzuty strony Postęp (`figures/app_progress.png`) i zablokowanego Porównania metod (`figures/app_locked.png`)
- Funkcje kolejnych etapów widoczne z nakładką „Dostępne w Etapie X”; na każdym spotkaniu odblokowujemy kolejne

---

## Blok H — dalej (slajdy 25–26)

### 25. Plan na kolejny etap (po #2)
Zgodnie z planem 3.1 / Etap 3 start:
1. **DistilBERT** (SST-2 + SNLI) + `predict_proba`
2. BiLSTM PL: analiza błędów i przygotowanie XAI (trening/import zakończone)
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
| `app_explorer.png` | 24a |
| `app_progress.png`, `app_locked.png` | 24b |

---

## Otwarte do ustalenia (przed LaTeX)

1. **Czas:** ścisnąć lit do 4 slajdów (3–6) czy zostawić 6 (3–8)?
2. **Aplikacja:** na żywo vs tylko zrzuty (zależnie od sali / Wi‑Fi)?
3. **Język slajdów:** PL (jak ten zarys) czy mix PL+EN terminy?
4. Czy slajd „Cel / RQ” osobno po spisie, czy RQ tylko w tytule + takeaway?

Gdy ustalisz 1–4, można z tego zrobić szkielet `.tex` pod szablon AGH (ramki `\section` / `\begin{frame}`).
