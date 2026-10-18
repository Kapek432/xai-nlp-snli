
## Aktualizacja EN/PL — 19.10.2026

Prezentacja na 26.10.2026 zawiera trzy nowe slajdy: uzasadnienie replikacji PL, dane/modele PL oraz rzeczywiste wyniki TF-IDF. RQ4 dotyczy powtarzalności obserwacji, bez izolowania wpływu języka.

- PolEmo2.0-IN: 4 klasy, 5783/723/722; TF-IDF test accuracy 82,69%, macro-F1 78,61%.
- CDSC-E: B → A, 8000/1000/1000; para 76,0%/51,86%, hipoteza 75,2%/44,08%, majority 74,4%/28,44% (accuracy/macro-F1).
- Seed 42, bez tuningu PL; źródła i run_id w `docs/PL - wyniki TF-IDF.md`. Nie deklarujemy istotności różnic.
- BiLSTM PL: przygotowany kod/notebook Colab i testy syntetyczne; pełny trening uruchamia użytkownik. Nie ma jeszcze wyników do prezentacji. Po imporcie trzeba uzupełnić slajdy i odświeżyć snapshot.
- Limity: PolEmo 256, CDSC 128 tokenów. Długości wybrano na train/val; zachowujemy informację o obcięciu.
- Kolejne spotkania: 09.11 (modele i XAI), 23.11 (oddanie). GloVe/fastText i bi-encoder są poza zakresem podstawowym.
- Starsze notatki poniżej opisują dotychczasową część EN. Kolejność i aktualny status wyznacza plik `report/prezentacje/spotkanie2/spotkanie2.tex`.

# Synteza literatury pod spotkanie 2

**Data:** 2026-10-13  
**Cel:** 1–2 slajdy „stan wiedzy” + uzasadnienie decyzji projektowych.

## 1. Przeglądy XAI w NLP (lokalne vs globalne)

Przegląd z tematu (Saleem et al., 2022) dotyczy głównie **globalnej** interpretacji. Nasz projekt używa metod **lokalnych** (IG, LIME, SHAP, attention rollout), bo:

- wyjaśniamy pojedynczą decyzję,
- da się je mierzyć metrykami wierności na przykładach (ERASER: comprehensiveness / sufficiency).

Przeglądy Madsen et al. / Atanasova et al. zadają ramę porównania metod i ostrzegają przed niespójną ewaluacją.

## 2. Ocena wyjaśnień (wierność)

ERASER i prace o faithfulness (Madsen, DeYoung et al.) definiują:

- **comprehensiveness** — spadek pewności po usunięciu ważnych słów,
- **sufficiency** — czy same ważne słowa wystarczają.

Ograniczenia: usuwanie słów tworzy teksty spoza rozkładu; metody oparte na maskowaniu (LIME/SHAP) mogą być faworyzowane. Stąd u nas **dwie strategie usuwania** i punkty odniesienia (random, occlusion).

## 3. Artefakty hipotezy w NLI

Gururangan et al. (2018), Poliak et al. (2018): klasyfikator **tylko na hipotezie** bije losowość na SNLI (~67–69%). Hipotezy zawierają schematy adnotacji (negacje → sprzeczność, ogólniejsze słowa → wynikanie).

W projekcie:

- baseline hyp-only jako diagnostyka,
- $M_H$ z wyjaśnień + **test interwencyjny** (podmiana przesłanki),
- wnioski ostrożne: „zależność od hipotezy”, nie „oszukiwanie”.

## 4. Attention jako wyjaśnienie

Jain & Wallace vs Wiegreffe & Pinter: wagi uwagi nie są automatycznie wyjaśnieniem. Attention rollout traktujemy jako tani punkt odniesienia dla transformera, spodziewamy się słabszej wierności niż IG/LIME/SHAP.

## 5. Co z tego wynika dla Sprintu 1

- SST-2 + SNLI/e-SNLI jako dane,
- TF-IDF+LR z dokładnymi atrybucjami (współczynnik × TF-IDF) pod RQ2,
- hyp-only obowiązkowy,
- **Decyzja:** zaznaczenia słów są dostępne w `niurl/eraser_esnli` (`premise_evidence_span`, `hypothesis_evidence_span`) → dodatek = zgodność z e-SNLI.
