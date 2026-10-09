---
tags:
  - projekt
  - studio-projektowe
  - plan
data: 2026-10-06
---
# Szczegółowy plan realizacji projektu

Plan jest ułożony wokół wystąpień (harmonogram, potem trzy raporty i oddanie). Każdy etap ma zadania i kryterium „gotowe", czyli co musicie mieć na wystąpienie. Tygodnie są orientacyjne.

## Etap 0: start (przed pierwszym wystąpieniem)

- Repozytorium Git ze strukturą: `data/`, `models/`, `explain/`, `eval/`, `notebooks/`, `report/` (LaTeX).
- Środowisko: Python, PyTorch, Hugging Face Transformers/Datasets, scikit-learn, Captum, `lime`, `shap`. Zapiszcie wersje w `requirements.txt`.
- Dostęp do GPU (Colab lub uczelnia). Do DistilBERT na SST-2 wystarczy darmowy Colab.
- Harmonogram, cel i zakres (dokument, który już mamy).

**Gotowe, gdy:** harmonogram zatwierdzony przez prowadzącego.

## Etap 1: fundament (do wystąpienia 2, ok. tyg. 5–6)

**Literatura** (zacznijcie od razu, bo od tego zaczyna się dokumentacja):

- przegląd z linku w temacie oraz oryginalne prace o Integrated Gradients, LIME, SHAP, attention rollout i ERASER,
- dyskusja „czy attention to wyjaśnienie?",
- zapisujcie notatki w formie szkicu sekcji „stan wiedzy".

**Dane:**

- SST-2 (lub IMDB) i SNLI z e-SNLI, wczytane przez Hugging Face Datasets,
- podział train/val/test, kontrola rozkładu klas,
- SNLI ma ponad 500 tys. par, więc od razu zaplanujcie podzbiór do treningu i stały podzbiór testowy do wyjaśnień (np. 500–1000 przykładów).

**Modele bazowe:**

- TF-IDF + regresja logistyczna dla obu zadań. Dla NLI osobne cechy premisy i hipotezy, trafność będzie wyraźnie niższa niż dla sentymentu i to jest oczekiwane,
- LSTM lub CNN na embeddingach, wytrenowany dla obu zadań,
- zapis modeli, ziaren losowych i metryk (accuracy, F1).

**Pierwsze wyjaśnienie:** wagi regresji dla baseline'u jako punkt odniesienia.

**Gotowe, gdy:** na wystąpieniu pokazujecie przegląd literatury, wyniki modeli bazowych i przykład wyjaśnienia z wag.

## Etap 2: transformer i metody XAI (do wystąpienia 3, ok. tyg. 9–10)

**Transformer:**

- fine-tuning DistilBERT (potem BERT-base, jeśli czas pozwoli) dla obu zadań,
- kontrola poprawności: trafność powinna wyraźnie przewyższać modele bazowe. Gdyby fine-tuning się przeciągał, awaryjnie użyjecie gotowych checkpointów z Hugging Face Hub, ale lepiej mieć własne.

**Wspólny interfejs** (najważniejszy element architektury):

- jedna funkcja `predict_proba(teksty)` dla każdego modelu,
- jeden format wyniku wyjaśnienia: lista par (słowo, ważność),
- **jednolita granularność na poziomie słów**: transformer działa na podsłowach, LIME na słowach, więc ważności podsłów trzeba agregować do słów. Bez tego metod nie da się uczciwie porównać.

**Metody:**

- Integrated Gradients przez Captum na warstwie embeddingów (LSTM i transformer), z agregacją po wymiarach embeddingu,
- LIME (`LimeTextExplainer`), działa na wszystkich modelach,
- SHAP z maskerem tekstowym, wolniejszy, więc stosujcie go na podzbiorze,
- attention rollout dla transformera,
- dla NLI zdecydujcie, jak obsłużyć parę zdań (perturbacje w obu zdaniach, czy tylko w hipotezie), i zapiszcie to jako decyzję metodologiczną.

**Metryki wierności** (według ERASER):

- _comprehensiveness_: spadek pewności po usunięciu top-k% słów,
- _sufficiency_: spadek pewności, gdy zostawiamy tylko top-k% słów,
- uśrednienie po kilku wartościach k (np. 1, 5, 10, 20, 50%),
- losowe ważności jako punkt odniesienia. Jeśli metoda nie bije losowości, coś jest nie tak.

**Gotowe, gdy:** wszystkie metody działają na wszystkich modelach dla przynajmniej jednego zadania i macie pierwsze liczby wierności.

## Etap 3: pełne eksperymenty (do wystąpienia 4, ok. tyg. 12)

- Pełna macierz: modele × metody × zadania na stałych podzbiorach testowych, z kilkoma ziarnami tam, gdzie metoda jest losowa.
- Tabele i wykresy wierności (krzywe w funkcji k).
- Czas działania każdej metody, bo to istotna cecha praktyczna.
- **Dodatki, jeśli czas pozwoli:**
    - zgodność z e-SNLI: porównanie top-k słów z ludzkimi podświetleniami (np. precision@k),
    - stabilność: korelacja rang ważności po drobnych zmianach tekstu oraz zmienność LIME/SHAP między uruchomieniami.
- Analiza: która metoda dla którego modelu i zadania wypada najlepiej, gdzie zawodzi i dlaczego.
- Decyzja o rozszerzeniu na polski (PolEmo2.0, CDSC-E), tylko jeśli macie zapas.

**Gotowe, gdy:** macie kompletne wyniki i wstępne wnioski, a dokumentacja ma szkielet z wypełnionymi sekcjami o danych i metodologii.

## Etap 4: oddanie projektu (ostatnie 3 zajęcia)

- Dokumentacja w LaTeX-ie w formie zbliżonej do artykułu: wstęp, stan wiedzy, cel i zakres, metodologia i dane, wyniki, dyskusja, wnioski.
- Uporządkowany kod z README: jak uruchomić i odtworzyć wyniki.
- Demo: np. notebook lub prosta aplikacja, w której wpisuje się zdanie i widać podświetlenia z różnych metod obok siebie.
- Prezentacja końcowa.

## Ryzyka i jak je ograniczyć

- **SHAP i LIME są wolne.** Stały, niewielki podzbiór testowy i wcześniejszy pomiar czasu.
- **Fine-tuning się przeciąga.** Mniejszy model lub podzbiór danych, awaryjnie gotowy checkpoint.
- **Niespójna granularność tokenów.** Wspólny interfejs od początku, nie na końcu.
- **Dokumentacja na ostatnią chwilę.** Piszcie sekcje na bieżąco, po każdym etapie.