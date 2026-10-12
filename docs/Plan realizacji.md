---

## tags:
data: 2026-10-13
ostatnia_aktualizacja: 2026-10-13

# Plan realizacji projektu (wersja 3 — sprinty)

Plan ułożony wokół **sprintów ~1,5–2 tygodniowych** i czterech spotkań przedmiotu. Taski są w kolejce bez przypisań do osób — bierze kto ma czas. Środowisko: Colab (trening i ciężkie runy) + lokalnie (dev, testy, debug).

Repozytorium gita jest wyżej (`Semestr4/`); kod i dokumenty projektu żyją w `StudioProjektowe/Projekt/`.

## Pomysł projektu

**Tytuł roboczy:** Wyjaśnialność sieci neuronowych przetwarzających język naturalny: porównanie metod XAI i wykrywanie artefaktów w zbiorze SNLI.

Dwie warstwy:

1. **Porównanie metod** (Integrated Gradients, LIME, SHAP, attention rollout oraz punkty odniesienia) na trzech modelach i dwóch zadaniach, oceniane przez wierność (comprehensiveness, sufficiency).
2. **Artefakty hipotezy** w SNLI: czy wyjaśnienia ujawniają zależność modelu od samej hipotezy, weryfikowane testem interwencyjnym (podmiana przesłanki).

**Pytania badawcze:**

- RQ1. Która metoda XAI jest najbardziej wierna dla którego modelu i zadania, i jak wynik zależy od strategii usuwania słów?
- RQ2. Czy implementacje metod są poprawne? (model liniowy, zupełność IG, zgodność z Captum)
- RQ3. Czy udział hipotezy w wyjaśnieniach NLI przewiduje ignorowanie przesłanki?



## Założenia organizacyjne


| Obszar             | Decyzja                                                                                               |
| ------------------ | ----------------------------------------------------------------------------------------------------- |
| Zespół             | 2 osoby, **bez sztywnego podziału** — wspólna kolejka tasków                                          |
| Rytm zajęć         | Spotkania co ~3 tygodnie; spotkanie 2 za ~2 tygodnie od 2026-10-13; spotkanie 4 = prezentacja końcowa |
| Sprinty            | ~1,5–2 tygodnie, dopasowane do kamieni milowych                                                       |
| Zakres             | Pełny zakres merytoryczny, realizowany **po kolei** (nie cięty z góry)                                |
| Compute            | Colab + lokalnie; wyniki syncowane do `results/`                                                      |
| Literatura / LaTeX | Na bieżąco po każdym sprincie, nie na końcu                                                           |




## Decyzje projektowe (merytoryka)


| Obszar             | Decyzja                                                                                                          |
| ------------------ | ---------------------------------------------------------------------------------------------------------------- |
| Zadania            | analiza sentymentu oraz NLI                                                                                      |
| Zbiory             | SST-2 oraz SNLI z e-SNLI                                                                                         |
| Modele             | baseline (TF-IDF + LR), BiLSTM (CNN jeśli IG na LSTM sprawi problemy), DistilBERT (BERT-base jeśli czas)         |
| Baseline NLI       | dodatkowo TF-IDF + LR tylko na hipotezie (diagnostyka artefaktów)                                                |
| Metody XAI         | IG (własna + Captum), LIME, SHAP, attention rollout (tylko transformer)                                          |
| Punkty odniesienia | losowe ważności, occlusion, gradient × input, wagi baseline'u                                                    |
| Ocena              | comp/suff + dwie strategie usuwania + bootstrap; wkład: artefakty SNLI; jeden dodatek: stabilność **lub** e-SNLI |
| Para zdań w NLI    | domyślnie perturbacje w obu zdaniach; ablacja: sama hipoteza (potwierdzić w S1)                                  |


Szczegóły pojęć, wzorów i pułapek: `docs/Harmonogram - wyjaśnienia.md`.

## Mapa sprintów


| Sprint | Okno (orientacyjnie) | Cel                     | Produkt                                                                    |
| ------ | -------------------- | ----------------------- | -------------------------------------------------------------------------- |
| **S0** | teraz → ~1 tyg.      | Setup + prototyp        | Prototyp DistilBERT HF + IG Captum + LIME; testy `words`; README           |
| **S1** | do **spotkania 2**   | Dane + baseline’y + lit | Pipeline danych, TF-IDF (+ hyp-only), przykład wag, decyzje, **slajdy #2** |
| **S2** | po #2 → środek cyklu | Modele neuralne         | BiLSTM/CNN + DistilBERT (oba zadania), wspólny interfejs                   |
| **S3** | do **spotkania 3**   | XAI + wierność          | Metody, testy RQ2, pierwsze comp/suff, **slajdy #3**                       |
| **S4** | po #3 → środek cyklu | Pełne eksperymenty      | Macierz wyników, bootstrap, czasy, artefakty ($M_H$, interwencja)          |
| **S5** | do **spotkania 4**   | Oddanie                 | Ablacje, dodatek, raport, demo, **prezentacja końcowa**                    |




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
| S0-3 | `common/words.py` + testy: agregacja WordPiece → słowa (suma / średnia / max), wykluczanie tokenów specjalnych                                                                                          | `uv run pytest` przechodzi na `words`     |
| S0-4 | Szkielety `explain/*` i `eval/*` (sygnatury + docstringi; IG: `backend=own|captum`; faithfulness: `removal=delete|mask`)                                                                                | Moduły się importują                      |
| S0-5 | `notebooks/00_prototype.ipynb`: DistilBERT SST-2 z HF, 5–10 zdań, IG (Captum) + LIME, podświetlenia, czas                                                                                               | Notebook end-to-end                       |
| S0-6 | README + startowe wpisy w `docs/decisions.md`                                                                                                                                                           | Nowy członek ogarnia projekt z README     |
| S0-7 | Weryfikacja kompilacji `report/main.tex`                                                                                                                                                                | Raport się kompiluje                      |


**Poza kodem:** dostęp do Colaba, remote Gita (repo wyżej).

**Gotowe:** prototyp działa. Bez własnych zbiorów treningowych i bez własnego fine-tune’u.

---



## Sprint 1 — do spotkania 2 (~1 tyg.)

**Cel:** fundament danych, baseline’ów i literatury na wystąpienie 2.


| ID   | Task                                                                                                                                                          | Done gdy                                     |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------- |
| S1-1 | Loader SST-2: val z części train GLUE, test = dev (872); kontrola klas                                                                                        | Podziały zapisane / odtwarzalne              |
| S1-2 | Loader SNLI (+ e-SNLI): drop `label=-1`, stały podzbiór train + test wyjaśnień (np. 1000, stratyfikacja); sprawdzenie highlights e-SNLI w HF → `decisions.md` | Decyzja: dodatek = stabilność **lub** e-SNLI |
| S1-3 | TF-IDF + LR: SST-2 i SNLI (cechy P i H osobno); accuracy/F1                                                                                                   | Wyniki w `results/`                          |
| S1-4 | Baseline tylko hipoteza (NLI)                                                                                                                                 | Trafność + top współczynniki                 |
| S1-5 | Wyjaśnienie z wag: współczynnik × TF-IDF (ground truth pod RQ2)                                                                                               | 3–5 przykładów na slajdy                     |
| S1-6 | Literatura pod #2 (przeglądy, artefakty NLI, ERASER / faithfulness) + synteza                                                                                 | Notatki w `report/notes/`                    |
| S1-7 | Decyzje: para zdań w NLI, baseline IG, strategie usuwania, BiLSTM vs CNN                                                                                      | Wpisy z datą w `decisions.md`                |
| S1-8 | Materiał na **spotkanie 2**                                                                                                                                   | Lit + baseline’y + przykład wag              |


**Gotowe na #2:** przegląd literatury, wyniki modeli bazowych (w tym hyp-only), przykład wyjaśnienia, decyzje metodologiczne.

---



## Sprint 2 — modele neuralne (po #2 → środek cyklu)

**Cel:** trzy rodziny modeli na obu zadaniach przez wspólny interfejs.


| ID   | Task                                                                                  | Done gdy                              |
| ---- | ------------------------------------------------------------------------------------- | ------------------------------------- |
| S2-1 | BiLSTM lub CNN (wg S1-7): SST-2 + SNLI                                                | Checkpoint + accuracy/F1 w `results/` |
| S2-2 | Wrappery pod `predict_proba` (baseline, LSTM/CNN)                                     | Ten sam interfejs co S0-2             |
| S2-3 | Fine-tune DistilBERT: SST-2                                                           | Trafność wyraźnie > baseline          |
| S2-4 | Fine-tune DistilBERT: SNLI (podzbiór jeśli trzeba; awaryjnie checkpoint HF + notatka) | j.w.                                  |
| S2-5 | `configs/config.yaml`: ziarna, ścieżki, rozmiary, hiperparametry                      | Powtarzalny run z configu             |
| S2-6 | Uzupełnienie raportu: dane + modele                                                   | LaTeX z faktami, nie placeholderami   |


**Gotowe:** modele działają; bez pełnego porównania XAI.

---



## Sprint 3 — XAI + wierność → spotkanie 3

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
| S3-8 | Agregacja podsłów → słowa podpięta przed porównaniem                                            | Jedna granularność                                |
| S3-9 | Materiał na **spotkanie 3**                                                                     | Metody + RQ2 + pierwsze liczby                    |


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


**Gotowe:** pełne wyniki + rdzeń RQ3; ablacje i packing na S5.

---



## Sprint 5 — oddanie → spotkanie 4

**Cel:** ablacje, jeden dodatek, raport, demo, prezentacja.


| ID   | Task                                                         | Done gdy                    |
| ---- | ------------------------------------------------------------ | --------------------------- |
| S5-1 | Ablacje: agregacja, baseline IG, logit vs prob, kroki IG     | Tabele + dyskusja           |
| S5-2 | Jeden dodatek (decyzja S1-2): stabilność **albo** e-SNLI     | Wyniki + akapit w raporcie  |
| S5-3 | Raport LaTeX kompletny; weryfikacja wpisów `SPRAWDZIC` w bib | PDF jak artykuł             |
| S5-4 | README + skrypty odtwarzania tabel z `results/`              | Odtwarzalne kluczowe tabele |
| S5-5 | Demo: zdanie / para NLI → podświetlenia metod (+ $M_H`)      | Działa na kilku przykładach |
| S5-6 | Prezentacja końcowa + próba                                  | Materiał na #4              |
| S5-7 | Porządki repo (`decisions.md`, sandbox poza ścieżką główną)  | Czytelne repo               |


**Gotowe na #4:** raport + kod + demo + prezentacja.

---



## Status (checklist)

- [x] Spotkanie 1: harmonogram / pomysł (2026-10-13)
- [ ] Sprint 0: setup + prototyp
- [ ] Sprint 1 + spotkanie 2: fundament
- [ ] Sprint 2: modele neuralne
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



## Zmiany względem wersji 2


| Obszar             | Wersja 2                    | Wersja 3                                              |
| ------------------ | --------------------------- | ----------------------------------------------------- |
| Organizacja        | Etapy 0–4 pod wystąpienia   | Sprinty S0–S5 z taskami i DoD                         |
| Podział pracy      | Osoba A / Osoba B           | Wspólna kolejka, bez przypisań                        |
| Kalendarz          | Tygodnie 5–12 orientacyjnie | 4 spotkania (~co 3 tyg.), #2 za ~2 tyg.               |
| Zakres             | Pełny                       | Pełny, sekwencyjnie (bez cięć z góry)                 |
| Setup              | `requirements.txt` / pip    | uv + `pyproject.toml` (zgodnie z konwencją projektów) |
| Merytoryka RQ1–RQ3 | Bez zmian w rdzeniu         | Bez zmian w rdzeniu                                   |




## Następny krok

Zaczynamy od **Sprintu 0** (S0-1 … S0-7). Po domknięciu S0 odhaczamy checklistę i ruszamy S1 pod spotkanie 2.