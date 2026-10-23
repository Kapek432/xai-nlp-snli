# BiLSTM PL — pełne wyniki z Colaba

Status 19.10.2026: użytkownik wykonał notebook GPU i dostarczył `polish_bilstm_outputs.zip`. Zaimportowano dwa checkpointy, metryki i pełne przebiegi. Sprawdzono CRC i bezpieczne ścieżki ZIP, sumy wszystkich wejść, źródeł i wyjść oraz zgodność kopii kanonicznych z niezmiennymi przebiegami. Dane i kod treningowy są identyczne z lokalnymi plikami przed importem. Dowód: `results/polish_bilstm_import.json`.

Metryki pełnych testów odtworzono na CPU z dostarczonych checkpointów; sprawdzono predykcje API i dostępność obu modeli. Dowód: `results/polish_bilstm_verification.json`. Manifesty zachowują środowisko Colaba; brak rewizji Git w przesłanym pakiecie zastępują dokładne fingerprinty i snapshot źródeł.

## Wyniki testowe

- **PolEmo2.0-IN, n=722:** BiLSTM accuracy **77,42%**, macro-F1 **0,758**. TF-IDF: **82,69%**, **0,786**. BiLSTM słabszy o 5,26 p.p. accuracy i 0,028 macro-F1.
- **CDSC-E, n=1000:** BiLSTM accuracy **75,70%**, macro-F1 **0,604**. TF-IDF para: **76,00%**, **0,519**. Macro-F1 rośnie o 0,085 przy spadku accuracy o 0,3 p.p. Baseline większościowy: **74,40%**, **0,284**; TF-IDF tylko hipoteza: **75,20%**, **0,441**.

To pojedynczy seed 42 i ustalony protokół bez szerokiego tuningu PL. Różnice nie są testem istotności. Nie interpretujemy porównania z EN jako izolowanego wpływu języka.

## Selekcja i pokrycie wejścia

Maksymalnie 12 epok, patience 3, selekcja checkpointu przez **macro-F1 na val**, bez wyboru na teście. Embedding 100, hidden 128, jedna warstwa, dropout 0,3, lr 0,001, batch 48; embeddingi scratch.

- PolEmo: wybrana epoka **10/12**, val accuracy 77,18%, macro-F1 0,752; train accuracy 99,48%, macro-F1 0,994. Duża luka train–val wskazuje przeuczenie. Limit 256 obcina **50/722 (6,93%)** opinii testowych. F1: negative 0,810, positive 0,802, neutral 0,947, ambiguous 0,473.
- CDSC-E: wybrana epoka **7/10**, potem early stopping; val accuracy 76,30%, macro-F1 0,625; train accuracy 85,98%, macro-F1 0,802. Limit 128 nie obcina żadnej pary testowej. F1: entailment 0,254, neutral 0,846, contradiction 0,711. Recall entailment **17,89%**: większość tych przykładów trafia do neutral (156/190).

Limity długości wybrano na train/val przed treningiem. Powyższe pokrycie testu jest pomiarem po zakończeniu, nie podstawą dostrajania. Kierunek CDSC: B jako premise, A jako hypothesis.

## Pochodzenie i kolejne kroki

- PolEmo: `20261018T230602337861Z-polemo2_bilstm_train-af0adc80`.
- CDSC-E: `20261018T230705148547Z-cdsc_e_bilstm_train-bfdb9c18`.
- Metryki: `results/{polemo2,cdsc_e}_bilstm_metrics.csv`; raporty zawierają historię, macierze pomyłek i pokrycie każdego splitu.
- Modele: `models/bilstm/{polemo2,cdsc_e}.pt`; pełne przebiegi: `results/runs/<run_id>/`. Te duże artefakty są lokalne i ignorowane przez Git; źródłowy ZIP pozostaje w Downloads.
- UI: Eksplorator -> PL -> dataset -> BiLSTM; Wyniki -> PL -> dataset/run -> test. BiLSTM udostępnia predykcję; kolejne metody XAI są nadal osobnym etapem.

Następnie: analiza błędów, implementacja i walidacja IG oraz metod perturbacyjnych, a równolegle przygotowanie treningów transformerów DistilBERT EN / HerBERT PL. Nie dostrajamy modeli na zaobserwowanych wynikach testu.
