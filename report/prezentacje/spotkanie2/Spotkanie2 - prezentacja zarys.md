# Spotkanie 2 — zarys merytoryczny EN/PL

1. **Cel i RQ1–RQ4:** wierność XAI, poprawność implementacji, zależność od hipotezy oraz powtarzalność obserwacji w zadaniach PL. To nie eksperyment izolujący przyczynowy wpływ języka.
2. **Literatura i decyzje:** lokalne wyjaśnienia, ERASER, artefakty hipotezy, ograniczenia interpretacji attention i perturbacji.
3. **Dane EN/PL:** wspólna tabela czterech datasetów, przykłady SST-2 obok PolEmo i SNLI obok CDSC-E, podziały i rozkłady klas EN obok PL. PolEmo ma cztery klasy; CDSC-E: B jako P, A jako H. e-SNLI highlights tylko dla EN.
4. **TF-IDF:** mechanizm, sąsiadujące wyniki EN/PL, wykresy baseline'ów, para vs hipoteza, cechy klas i udział wag segmentów. Wagi współczynników nie zastępują testu interwencyjnego.
5. **BiLSTM:** wspólna architektura, rola train/val/test, przeuczenie, wyjaśnienie obcinania tekstu i sąsiadujące wyniki. EN po tuningu wybiera accuracy na val; PL wybiera macro-F1 na val. Nie mieszamy tych protokołów.
6. **Porównanie:** EN i PL, różnice accuracy i macro-F1, macierze pomyłek obu języków, ograniczenia obecnych wyników i wnioski.
7. **Aplikacja:** dostępne modele i analizy EN/PL; mapa postępu pokazuje rzeczywiste funkcje oraz zablokowane funkcje planowane, w tym HerBERT.
8. **Kolejne etapy:** embeddingi, bi-encoder, transformery, XAI, pełne próby i kilka seedów, wszystkie cztery osie ablacji, raport i demo. Bez dat organizacyjnych w slajdach.

Kolejność i numery: [outline](Spotkanie2%20-%20outline.md). Przykłady PL: `results/presentation_dataset_examples.json`, zawierający ID, fragmenty tekstów i hashe źródeł. Analiza PL: `scripts/analyze_polish.py` i `results/polish_analysis_run.json`.
