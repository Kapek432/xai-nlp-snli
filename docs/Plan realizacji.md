---

## tags:
data: 2026-10-13 ostatnia_aktualizacja: 2026-10-19 wersja_planu: 4.0

---

# Plan realizacji projektu (wersja 4.0 — EN/PL)

> Aktualizacja po spotkaniu 2: prezentacja zakończona. Bieżącą kolejkę prac, kryteria odbioru i materiały na następny etap opisuje [plan spotkania 3](Spotkanie3%20-%20plan%20implementacji%20i%20materialow.md). Pełny zakres EN/PL pozostaje zgodny z [planem rozszerzenia PL](Plan%20rozszerzenia%20PL.md). Poniższy dokument zachowuje historyczny plan EN; w razie rozbieżności obowiązują te dwa dokumenty.

Plan ułożony wokół **sprintów ~1,5–2 tygodniowych** i czterech spotkań przedmiotu. Taski są w kolejce bez przypisań do osób — bierze kto ma czas. Środowisko: Colab (trening i ciężkie runy) + lokalnie (dev, testy, debug).

Repozytorium: [Kapek432/xai-nlp-snli](https://github.com/Kapek432/xai-nlp-snli) (osobny git root; wcześniej `Semestr4/StudioProjektowe/Projekt/`).

## Bieżące priorytety wersji 4.0

- Do 26.10: fundament EN/PL, rzeczywiste TF-IDF PL (wykonane), BiLSTM PL (trening i import wykonane); materiały spotkania 2.
- Do 09.11: porównanie embeddingów i bi-encoder B EN/PL, DistilBERT EN i HerBERT PL, metody XAI oraz pierwsza wierność.
- 10–15.11: pełne porównania embeddingów i A/B, eksperymenty i artefakty SNLI/CDSC-E.
- Do 23.11: pełne ablacje, raport, demo i prezentacja końcowa.

Korekta zakresu na polecenie użytkownika: bi-encoder B i porównanie scratch/GloVe/fastText są obowiązkowe, także po rozszerzeniu o PL. Zadania embeddingów oraz wariantu B w S2 pozostają aktywne. Zachowujemy pełną siatkę ablacji, pierwotne rozmiary prób i kilka seedów; PL rozszerza zakres. Aktualny status: etapy 1–2 PL wykonane; etap 3 obejmuje już zaimportowane i zweryfikowane pełne wyniki BiLSTM PL. Następny etap: porównanie embeddingów, bi-encoder B, metody XAI i transformery.

## Pomysł projektu

**Tytuł roboczy:** Wyjaśnialność sieci neuronowych przetwarzających język naturalny: porównanie metod XAI i wykrywanie artefaktów w zbiorze SNLI.

Dwie warstwy:

1. **Porównanie metod** (Integrated Gradients, LIME, SHAP, attention rollout oraz punkty odniesienia) na trzech modelach i dwóch zadaniach, oceniane przez wierność (comprehensiveness, sufficiency).
2. **Artefakty hipotezy** w SNLI: czy wyjaśnienia ujawniają zależność modelu od samej hipotezy, weryfikowane testem interwencyjnym (podmiana przesłanki).

**Pytania badawcze:**

- RQ1. Która metoda XAI jest najbardziej wierna dla którego modelu i zadania, i jak wynik zależy od strategii usuwania słów?
- RQ2. Czy implementacje metod są poprawne? (model liniowy, zupełność IG, zgodność z Captum)
- RQ3. Czy udział hipotezy w wyjaśnieniach NLI przewiduje ignorowanie przesłanki?
- RQ4. Czy obserwacje powtarzają się w polskich zadaniach przy uwzględnieniu różnic danych/modeli?



## Założenia organizacyjne


| Obszar             | Decyzja                                                                                               |
| ------------------ | ----------------------------------------------------------------------------------------------------- |
| Zespół             | 2 osoby, **bez sztywnego podziału** — wspólna kolejka tasków                                          |
| Rytm zajęć         | Spotkania 26.10, 09.11, 23.11.2026; spotkanie 4 = prezentacja końcowa |
| Sprinty            | Tygodniowe okna prac do kolejnych spotkań                                                       |
| Zakres             | Pełny zakres merytoryczny, realizowany **po kolei** (nie cięty z góry)                                |
| Compute            | Colab + lokalnie; wyniki syncowane do `results/`                                                      |
| Literatura / LaTeX | Na bieżąco po każdym sprincie, nie na końcu                                                           |




## Decyzje projektowe (merytoryka)


| Obszar             | Decyzja                                                                                                          |
| ------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Zadania            | analiza sentymentu oraz NLI                                                                                      |
| Zbiory             | SST-2 i SNLI/e-SNLI (EN), PolEmo-IN i CDSC-E (PL)                                                                                         |
| Modele             | baseline (TF-IDF + LR), BiLSTM (CNN jeśli IG na LSTM sprawi problemy), DistilBERT (BERT-base jeśli czas)         |
| Baseline NLI       | dodatkowo TF-IDF + LR tylko na hipotezie (diagnostyka artefaktów)                                                |
| Metody XAI         | IG (własna + Captum), LIME, SHAP, attention rollout (tylko transformer)                                          |
| Punkty odniesienia | losowe ważności, occlusion, gradient × input, wagi baseline'u                                                    |
| Ocena              | comp/suff + dwie strategie usuwania + bootstrap; wkład: artefakty SNLI; jeden dodatek: stabilność **lub** e-SNLI |
| Para zdań w NLI    | perturbacje w obu zdaniach (potwierdzone); ablacja: sama hipoteza                                                 |


Szczegóły pojęć, wzorów i pułapek: `docs/Harmonogram - wyjaśnienia.md`.

## Mapowanie na harmonogram (LaTeX)

| Harmonogram | Sprinty | Spotkanie | Odblokowane w aplikacji |
| --- | --- | --- | --- |
| Etap 1 — Harmonogram | (przed S0) | #1 ✓ | — |
| Etap 2 — Fundament | **S0 + S1** (w tym BiLSTM/CNN i aplikacja S1c) | **#2** | Eksplorator TF-IDF + BiLSTM, Wyniki, Postęp |
| Etap 3 — Metody XAI | **S2** (DistilBERT) + **S3** (metody + wierność) | **#3** | DistilBERT, metody XAI, Porównanie metod |
| Etap 4 — Wyniki | **S4** | (w trakcie / przed #4) | Wierność, Artefakty SNLI |
| Etap 5 — Oddanie | **S5** | **#4** | e-SNLI, ablacje, dopracowanie |

## Aplikacja i odblokowywanie etapów

Zamiast prostego demo na końcu: **pełna aplikacja od spotkania 2** (React + FastAPI). Każda funkcja ma przypisany etap i status `live` / `locked` w sekcji `app.features` w `configs/config.yaml`. Zablokowane widoki pokazują atrapę z danymi przykładowymi, rozmytą, z nakładką „Dostępne w Etapie X”. Na każdym spotkaniu odblokowujemy kolejną część, więc postęp widać w samej aplikacji i na stronie „Postęp”.

- **Backend** `api/` (FastAPI): `/api/capabilities`, `/api/models`, `/api/predict`, `/api/explain`, `/api/metrics`, `/api/figures/{name}`. Modele przez wspólny `PredictProbaModel`.
- **Frontend** `web/` (Vite + React + TypeScript + Tailwind + shadcn/ui + Recharts): Eksplorator, Porównanie metod, Wierność, Artefakty SNLI, Wyniki, Postęp.
- **Odblokowanie** = implementacja + zmiana `status: locked` -> `live` w configu. Modele i metody w Eksploratorze odblokowują się bez zmian we frontendzie (wystarczy backend w `api/`); w widokach-atrapach (`web/src/mocks/`) podmienia się dane przykładowe na prawdziwe z `results/`.

| Etap | Funkcje w aplikacji |
| --- | --- |
| 2 (#2, na żywo) | Eksplorator: TF-IDF + LR (SST-2, SNLI para, hyp-only) z wyjaśnieniem z wag i podświetleniem; BiLSTM: predykcja + prawdopodobieństwa; Wyniki (metryki + wykresy z `results/`); para vs hyp-only; Postęp |
| 3 (#3) | DistilBERT; IG / LIME / SHAP / attention rollout; occlusion / grad × input / random; wyjaśnienia BiLSTM; Porównanie metod (heatmapy obok siebie); pierwsze comp/suff |
| 4 | Wierność (comp/suff vs $k$, 95% CI, czasy metod); Artefakty SNLI ($M_H$, podmiana przesłanki, łatwe vs trudne) |
| 5 (#4) | Zgodność z e-SNLI highlights; ablacje; dopracowanie |

Uruchomienie: `uv run uvicorn api.main:app --reload` oraz `npm run dev` w `web/`.

## Mapa sprintów


| Sprint | Okno (orientacyjnie) | Cel | Produkt |
| --- | --- | --- | --- |
| **S0** | zrobione | Setup + prototyp | Prototyp DistilBERT HF + IG Captum + LIME; testy `words`; README |
| **S1** | do **spotkania 2** | **Etap 2 komplet:** dane, lit, TF-IDF (+ hyp-only), **BiLSTM/CNN**, decyzje, **aplikacja (S1c)** | Modele bazowe działają, wagi LR, aplikacja z mapą etapów, **slajdy #2** |
| **S2** | po #2 -> środek cyklu | Start Etapu 3: DistilBERT | Fine-tune DistilBERT (oba zadania), wrapper `predict_proba`, DistilBERT w aplikacji |
| **S3** | do **spotkania 3** | Etap 3: XAI + wierność | Metody, testy RQ2, pierwsze comp/suff, odblokowane metody w aplikacji, **slajdy #3** |
| **S4** | po #3 -> środek cyklu | Etap 4: pełne eksperymenty | Macierz, bootstrap, czasy, artefakty ($M_H$, interwencja), Wierność + Artefakty w aplikacji |
| **S5** | do **spotkania 4** | Etap 5: oddanie | Ablacje, dodatek, raport, e-SNLI w aplikacji, **prezentacja końcowa** |




### Zasady kolejki

1. Brak przypisań do osób — task z góry listy, kto ma czas.
2. Po tasku: artefakt w `results/`, `docs/decisions.md` lub `report/decisions/`.
3. Literatura i fragmenty LaTeX-a dopisywane na bieżąco.
4. Colab = trening i ciężkie runy; lokalnie = interface, testy, debug.

---



## Sprint 0 — setup + prototyp (~1 tyg.)

**Cel:** po sklonowaniu i instalacji zależności działa cienki prototyp end-to-end; reszta projektu ma miejsce w strukturze.


| ID   | Task                                                                                                                                                                                                    | Done gdy                                  |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| S0-1 | Struktura repo (`configs/`, `common/`, `explain/`, `eval/`, `data/`, `models/`, `results/`, `tests/`, `notebooks/`) + `.gitignore` + zależności (`pyproject.toml` / uv, ewentualnie `requirements.txt`) | Czyste środowisko instaluje się poprawnie |
| S0-2 | `common/interface.py`: protokół `predict_proba`, klasa `Explanation` (słowo, ważność, premisa/hipoteza, metadane)                                                                                       | Importowalny interfejs                    |
| S0-3 | `common/words.py` + testy: agregacja WordPiece -> słowa (suma / średnia / max), wykluczanie tokenów specjalnych                                                                                          | `uv run pytest` przechodzi na `words`     |
| S0-4 | Szkielety `explain/*` i `eval/*` (sygnatury + docstringi; IG: `backend=own|captum`; faithfulness: `removal=delete|mask`)                                                                                | Moduły się importują                      |
| S0-5 | `notebooks/00_prototype.ipynb`: DistilBERT SST-2 z HF, 5–10 zdań, IG (Captum) + LIME, podświetlenia, czas                                                                                               | Notebook end-to-end                       |
| S0-6 | README + startowe wpisy w `docs/decisions.md`                                                                                                                                                           | Nowy członek ogarnia projekt z README     |
| S0-7 | Weryfikacja kompilacji `report/main.tex`                                                                                                                                                                | Raport się kompiluje                      |


**Poza kodem:** dostęp do Colaba, remote Gita (repo wyżej).

**Gotowe:** prototyp działa. Bez własnych zbiorów treningowych i bez własnego fine-tune’u.

---



## Sprint 1 — do spotkania 2 (= Harmonogram Etap 2)

**Cel:** komplet fundamentu z harmonogramu: lit + dane + baseline’y + **BiLSTM/CNN** + decyzje.

### S1a — dane, baseline’y, lit (zrobione)


| ID | Task | Done gdy | Status |
| --- | --- | --- | --- |
| S1-1 | Loader SST-2 | Podziały zapisane | ✓ |
| S1-2 | Loader SNLI + highlights e-SNLI | Decyzja dodatku | ✓ (e-SNLI) |
| S1-3 | TF-IDF + LR: SST-2 i SNLI | Wyniki w `results/` | ✓ |
| S1-4 | Baseline tylko hipoteza | Trafność + top współczynniki | ✓ |
| S1-5 | Wyjaśnienie z wag | Przykłady na slajdy | ✓ |
| S1-6 | Literatura + synteza | `docs/Synteza - spotkanie 2.md` | ✓ |
| S1-7 | Decyzje metodologiczne | `docs/decisions.md` | ✓ |

### S1b — BiLSTM/CNN (przed #2)


| ID | Task | Done gdy | Status |
| --- | --- | --- | --- |
| S1-9 | BiLSTM scratch: SST-2 — trening, checkpoint | Accuracy/F1 w `results/bilstm_metrics.csv`; `models/bilstm/sst2.pt` | ✓ |
| S1-10 | BiLSTM SNLI wariant **A** (`<sep>`) | j.w. (`snli.pt`) | ✓ |
| S1-11 | Wrapper `predict_proba` dla BiLSTM | `neural/bilstm.py` -> `PredictProbaModel` | ✓ |
| S1-12 | Porównanie TF-IDF vs BiLSTM + outline #2 | `docs/Spotkanie2 - outline.md` | ✓ |
| S1-13 | Materiał na **spotkanie 2** | Lit + baseline’y + BiLSTM + wagi + decyzje | ✓ (slajdy do złożenia) |


### S1c — aplikacja React + FastAPI (przed #2)

| ID | Task | Done gdy | Status |
| --- | --- | --- | --- |
| APP-1 | Szkielet API (`api/`) + `/api/capabilities` z `app.features` w configu | `uv run pytest tests/test_api.py` | ✓ |
| APP-2 | Szkielet `web/` (Vite, React, TS, Tailwind, shadcn/ui, Recharts) + nawigacja + `LockedOverlay` | `npm run build` | ✓ |
| APP-3 | Eksplorator: TF-IDF + LR z wyjaśnieniem i podświetleniem; BiLSTM predict | SST-2 i para SNLI vs hyp-only działają w przeglądarce | ✓ |
| APP-4 | Strony Wyniki (metryki + wykresy) i Postęp (oś etapów) | Dane z `results/` | ✓ |
| APP-5 | Atrapy widoków Etapów 3–5 z nakładką „Dostępne w Etapie X” | Nakładki widoczne | ✓ |
| APP-6 | Usunięcie Streamlit + README / instrukcja uruchomienia | Brak `demo/`; README aktualne | ✓ |

**Gotowe na #2 (zgodnie z harmonogramem):** przegląd literatury, działające modele bazowe (**TF-IDF + hyp-only + BiLSTM/CNN**), pierwsze proste wyjaśnienie (wagi baseline’u), decyzje metodologiczne, **aplikacja z widocznym planem kolejnych etapów**.

---



## Sprint 2 — DistilBERT (po #2; start Etapu 3)

**Cel:** transformer na obu zadaniach przez wspólny interfejs (BiLSTM już z S1b).


| ID | Task | Done gdy |
| --- | --- | --- |
| S2-1 | Fine-tune DistilBERT: SST-2 | Trafność wyraźnie > baseline i BiLSTM (lub uzasadniony wyjątek) |
| S2-2 | Fine-tune DistilBERT: SNLI (podzbiór jeśli trzeba; awaryjnie checkpoint HF + notatka) | j.w. |
| S2-3 | Wrapper `predict_proba` dla DistilBERT | Ten sam interfejs co baseline/BiLSTM |
| S2-4 | Config: hiperparametry fine-tune’u, ziarna, ścieżki | Powtarzalny run z `configs/config.yaml` |
| S2-5 | Uzupełnienie raportu: sekcja modeli | LaTeX z faktami |
| S2-6 | BiLSTM EN/PL: scratch vs GloVe EN i fastText EN/PL + fine-tune | Tabela embedów w `results/` |
| S2-7 | BiLSTM NLI EN/PL wariant **B** (osobne kodowanie zdań) + porównanie z A | Metryki A vs B; wpis w `decisions.md` |
| S2-8 | Aplikacja: DistilBERT w rejestrze modeli API; `model_distilbert` -> `live` | Predykcja DistilBERT w Eksploratorze |


**Gotowe:** trzy rodziny modeli działają; metody XAI w S3.

---



## Sprint 3 — XAI + wierność -> spotkanie 3

**Cel:** metody, testy poprawności (RQ2), pierwsze liczby wierności.


| ID   | Task                                                                                            | Done gdy                                          |
| ---- | ----------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| S3-1 | IG: implementacja własna + Captum na embeddingach                                               | Działa na LSTM/CNN i DistilBERT                   |
| S3-2 | Testy RQ2: analityczny IG, zupełność vs $m$, zgodność z Captum, odtwarzanie atrybucji liniowych | Testy/notebook + wykres $\delta(m)$               |
| S3-3 | LIME na wszystkich modelach (NLI: perturbacja obu zdań)                                         | Format `Explanation`                              |
| S3-4 | SHAP na małym stałym podzbiorze (200–300) + pomiar czasu                                        | Wyniki + wpis o rozmiarze                         |
| S3-5 | Attention rollout (transformer)                                                                 | Ważności z rollout                                |
| S3-6 | Punkty odniesienia: random, occlusion, grad × input                                             | Porównywalne z metodami                           |
| S3-7 | Faithfulness: comp/suff, kilka $k$, dwie strategie usuwania, bootstrap                          | Pierwsze tabele (min. DistilBERT × SST-2 komplet) |
| S3-8 | Agregacja podsłów -> słowa podpięta przed porównaniem                                            | Jedna granularność                                |
| S3-9 | Materiał na **spotkanie 3**                                                                     | Metody + RQ2 + pierwsze liczby                    |
| S3-10 | Aplikacja: metody w `/api/explain`, wyjaśnienia BiLSTM, Porównanie metod -> `live`             | Heatmapy metod obok siebie w przeglądarce         |


**Gotowe na #3:** pipeline XAI, dowód poprawności IG, pierwsze wyniki ilościowe.

---



## Sprint 4 — pełne eksperymenty + artefakty

**Cel:** komplet wyników porównawczych (RQ1) i rdzeń analizy artefaktów (RQ3).


| ID   | Task                                                                          | Done gdy                            |
| ---- | ----------------------------------------------------------------------------- | ----------------------------------- |
| S4-1 | Macierz: modele × metody × zadania; kilka ziaren dla metod losowych           | CSV/tabele w `results/`             |
| S4-2 | Wykresy comp/suff vs $k$ + 95% CI (w tym sparowane Δ)                         | Figury do raportu                   |
| S4-3 | Czasy metod (średnia / przykład)                                              | Tabela koszt vs jakość              |
| S4-4 | $M_H$, $\bar{a}_H$, $\bar{a}_P$ (bez tokenów specjalnych)                     | Liczby per model/metoda             |
| S4-5 | Top słowa hipotezy vs współczynniki hyp-only                                  | Korelacja rang / overlap top-$k$    |
| S4-6 | Test interwencyjny: podmiana $P$; per etykieta; $\Delta_{\text{prem}}$; AUROC | Ostrożne wnioski („zależność od H”) |
| S4-7 | Łatwe vs trudne (pewność hyp-only)                                            | Trafność i $M_H$ w obu grupach      |
| S4-8 | Sekcja wyników w LaTeX                                                        | `wyniki.tex` z liczbami             |
| S4-9 | Aplikacja: strony Wierność i Artefakty SNLI na danych z `results/` -> `live`   | Krzywe comp/suff, $M_H$, podmiana P |


**Gotowe:** pełne wyniki + rdzeń RQ3; ablacje i packing na S5.

---



## Sprint 5 — oddanie -> spotkanie 4

**Cel:** ablacje, jeden dodatek, raport, dopracowana aplikacja, prezentacja.


| ID   | Task                                                         | Done gdy                    |
| ---- | ------------------------------------------------------------ | --------------------------- |
| S5-1 | Ablacje: agregacja, baseline IG, logit vs prob, kroki IG     | Tabele + dyskusja           |
| S5-2 | Jeden dodatek (decyzja S1-2): stabilność **albo** e-SNLI     | Wyniki + akapit w raporcie  |
| S5-3 | Raport LaTeX kompletny; weryfikacja wpisów `SPRAWDZIC` w bib | PDF jak artykuł             |
| S5-4 | README + skrypty odtwarzania tabel z `results/`              | Odtwarzalne kluczowe tabele |
| S5-5 | Aplikacja: e-SNLI highlights + ablacje -> `live`; dopracowanie | Wszystkie funkcje `live`    |
| S5-6 | Prezentacja końcowa + próba                                  | Materiał na #4              |
| S5-7 | Porządki repo (`decisions.md`, sandbox poza ścieżką główną)  | Czytelne repo               |


**Gotowe na #4:** raport + kod + kompletna aplikacja + prezentacja.

---



## Status (checklist)

- [x] Spotkanie 1: harmonogram / pomysł (2026-10-13)
- [x] Sprint 0: setup + prototyp (2026-10-13)
- [x] Sprint 1a: dane + TF-IDF (+ hyp-only) + lit + decyzje (2026-10-13)
- [x] Sprint 1b: **BiLSTM** A + scratch (SST-2 + SNLI) — Etap 2 przed #2
- [x] Sprint 1c: aplikacja React + FastAPI z nakładkami etapów (zastępuje Streamlit)
- [x] Spotkanie 2: prezentacja (materiały: `report/prezentacje/spotkanie2/`)
- [ ] Sprint 2: DistilBERT (start Etapu 3)
- [ ] Sprint 3 + spotkanie 3: XAI + wierność
- [ ] Sprint 4: pełne eksperymenty + artefakty
- [ ] Sprint 5 + spotkanie 4: oddanie



## Ryzyka

- **SHAP/LIME wolne** — stały mały podzbiór; czas mierzyć od S0/S3.
- **Fine-tuning się przeciąga** — mniejszy podzbiór SNLI; awaryjnie checkpoint HF.
- **Niespójna granularność tokenów** — agregacja do słów od S0, nie na końcu.
- **Metryki usuwania są stronnicze** — dwie strategie, dyskusja OOD i okrężności wobec LIME/SHAP.
- **Artefakty zbyt interpretacyjne** — obowiązkowy test interwencyjny; wnioski ostrożne; analiza per etykieta.
- **Brak highlights e-SNLI** — decyzja w S1; domyślnie stabilność.
- **IG na LSTM (cuDNN)** — czas zarezerwowany; zamiennik CNN.
- **Dokumentacja na ostatnią chwilę** — sekcje LaTeX po każdym sprincie.
- **Git wyżej niż katalog projektu** — commitować z właściwego katalogu repo; nie zakładać, że `Projekt/` to root gita.



## Zmiany względem wersji 3.1

| Obszar | Wcześniej (3.1) | Teraz (3.2) |
| --- | --- | --- |
| Demo | Streamlit (TF-IDF) teraz, pełne demo dopiero w S5 | Pełna aplikacja React + FastAPI od #2 (S1c), funkcje odblokowywane per etap |
| Sprinty S2–S5 | Bez zadań UI | Każdy sprint kończy się odblokowaniem funkcji w aplikacji (S2-8, S3-10, S4-9, S5-5) |
| Streamlit | `demo/streamlit_baselines.py` | Usunięty |

## Zmiany względem wersji 2 / 3.0


| Obszar | Wcześniej | Teraz (3.1) |
| --- | --- | --- |
| Organizacja | Etapy -> sprinty | Sprinty **zmapowane 1:1 na etapy harmonogramu** |
| Etap 2 / #2 | S1 bez BiLSTM (błąd) | **S1a + S1b** = baseline’y **i** BiLSTM/CNN przed #2 |
| Etap 3 | BiLSTM+DistilBERT w S2 | S2 = DistilBERT; S3 = metody XAI |
| Podział pracy | A/B -> kolejka | Bez zmian (kolejka) |
| Setup | pip -> uv | Bez zmian |




## Następny krok

**Następne:** Etap 3 EN/PL: wspólne mapowanie słów i gradienty, DistilBERT/HerBERT, GloVe/fastText i bi-encoder B, metody XAI, testy poprawności oraz pierwsze comp/suff i porównania w aplikacji. Kolejność, kryteria odbioru i materiały: [plan spotkania 3](Spotkanie3%20-%20plan%20implementacji%20i%20materialow.md).
