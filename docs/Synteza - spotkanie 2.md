# Synteza na spotkanie 2 — projekt EN/PL

## Zakres i stan

Sentyment: SST-2 (EN, 2 klasy) i PolEmo2.0-IN (PL, 4 klasy). NLI: SNLI (EN) i CDSC-E (PL, 3 klasy). Działają TF-IDF i BiLSTM scratch oraz wspólny Eksplorator i Wyniki. e-SNLI highlights dotyczą EN. Różnice danych, domen, klas i modeli nie izolują wpływu języka.

## Najważniejsze wyniki testowe

- SST-2: TF-IDF accuracy 82,22%, BiLSTM 80,62%.
- SNLI: TF-IDF para 62,02%, tylko H 62,66%, BiLSTM 62,57%.
- PolEmo: TF-IDF accuracy 82,69%, macro-F1 0,786; BiLSTM 77,42%, 0,758.
- CDSC-E: TF-IDF para 76,00%, 0,519; tylko H 75,20%, 0,441; BiLSTM 75,70%, 0,604; majority 74,40%, 0,284.

Seed 42. Źródła: kanoniczne CSV i manifesty w `results/`. Pojedynczy przebieg nie rozstrzyga istotności. BiLSTM PL był trenowany w Colabie; metryki testu odtworzono z checkpointów na CPU.

## Interpretacja

TF-IDF przewyższa BiLSTM w sentymencie. W CDSC-E macro-F1 BiLSTM rośnie, ale recall entailment to 17,89%; przewaga neutral wymaga raportowania majority i wyników klasowych. W PolEmo widać przeuczenie i trudność ambiguous. Silne wagi cech H i wyniki hyp-only są diagnostyką, nie dowodem ignorowania P.

Wykresy EN/PL obejmują rozkłady klas, cechy LR, para vs hipoteza, udział wag segmentów, metryki, pomyłki oraz wyniki train/val/test. Galeria obu języków pomija krzywe kolejnych epok, zachowując porównania train/val/test. Analizy mają osobne manifesty, a metryki testowe EN odtworzono z modeli bez ponownego treningu. Przykłady na slajdach pochodzą z rzeczywistych rekordów train.

## Kolejne etapy

Embeddingi GloVe EN / fastText EN/PL, bi-encoder B, DistilBERT i HerBERT, własne IG + Captum, LIME, SHAP i rollout, wierność i artefakty NLI, wszystkie cztery osie ablacji. Próbki XAI do 1000/250; treningi i pełne XAI na 42/43/44; metody losowe 101/102/103. Obecne PL 200/50 pozostają pilotażem. Pełne eksperymenty są planowane, nie udajemy gotowych wyników.

Materiały prezentują EN/PL jako jeden projekt, bez dat organizacyjnych i opisów historii zmiany zakresu. Kolejność: [outline](Spotkanie2%20-%20outline.md).
