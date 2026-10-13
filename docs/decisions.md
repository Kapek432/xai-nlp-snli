# Dziennik decyzji metodologicznych

| Data | Decyzja | Uzasadnienie |
| --- | --- | --- |
| 2026-10-13 | Zadania: SST-2 + SNLI (e-SNLI) | Rdzeń projektu: porównanie XAI + artefakty hipotezy |
| 2026-10-13 | Modele: TF-IDF+LR, BiLSTM/CNN, DistilBERT | Trzy poziomy złożoności; BERT-base opcjonalnie |
| 2026-10-13 | Metody: IG (own+Captum), LIME, SHAP, attention rollout | Pokrycie gradientowe, perturbacyjne i attention |
| 2026-10-13 | Punkty odniesienia: random, occlusion, grad×input, wagi LR | Sanity checks i dolna granica wierności |
| 2026-10-13 | Metryki: comp/suff, dwie strategie usuwania, bootstrap | Zgodnie z ERASER + drobiazgowość statystyczna |
| 2026-10-13 | NLI: perturbacje obu zdań (domyślnie) | Wymagane do pomiaru $M_H$; ablacja: sama hipoteza |
| 2026-10-13 | Polski poza zakresem | Ograniczenie zakresu na jeden semestr |
| 2026-10-13 | Dodatek: stabilność **lub** e-SNLI | Decyzja po sprawdzeniu highlights w HF (Sprint 1) |
| 2026-10-13 | Compute: Colab + lokalnie | Trening/runy na GPU w Colabie; dev lokalnie |
| 2026-10-13 | Organizacja: wspólna kolejka tasków (2 osoby) | Bez sztywnego podziału A/B |
| 2026-10-13 | Python 3.12 (uv), zakres `>=3.11,<3.14` | Lepsze wheel’e Torch/Captum niż na 3.14 |
| 2026-10-13 | Lokalny cache DistilBERT SST-2 w `models/hf/distilbert-sst2` | HF Xet/timeouty; prototyp nie zależy od Hub przy offline |
| 2026-10-13 | Raport: `tectonic main.tex` | Brak pełnego TeX Live lokalnie; PDF się buduje |
