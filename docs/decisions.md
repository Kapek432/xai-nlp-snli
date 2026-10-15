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
| 2026-10-13 | SST-2 z `nyu-mll/glue` (nie legacy `glue`) | Aktualne ID na HF Hub |
| 2026-10-13 | SNLI z `stanfordnlp/snli`; train subset 50k | Szybkie baseline’y; pełny train później opcjonalnie |
| 2026-10-13 | **Dodatek = e-SNLI highlights** (`niurl/eraser_esnli`) | `premise_evidence_span` / `hypothesis_evidence_span` dostępne; legacy `esnli` nieładowny |
| 2026-10-13 | NLI: perturbacje obu zdań (potwierdzone) | Potrzebne do $M_H$; ablacja: sama hipoteza |
| 2026-10-13 | IG baseline: `[PAD]` na tokenach treści | Standard Captum; specjalne tokeny bez zmian |
| 2026-10-13 | Faithfulness removal: `delete` **i** `mask` | Raportujemy obie strategie |
| 2026-10-13 | Model średni: **BiLSTM** (CNN awaryjnie) | CNN tylko jeśli IG/cuDNN zablokuje LSTM |
| 2026-10-13 | Lekki grid TF-IDF+LR (`C`, n-gramy, `max_features`) na val | Baseline v1 dostrojony; wynik w `baseline_tuning.json` |
| 2026-10-13 | Przykłady wyjaśnień w `config.yaml` (curated + sample z testu) | Bez hardcode w skryptach |
| 2026-10-13 | ~~Demo UI: Streamlit, na start tylko TF-IDF+LR~~ (zastąpione 2026-10-15) | Minimalna wersja teraz; pełne XAI w Sprint 5 |
| 2026-10-13 | Plan 3.1: BiLSTM w S1b **przed #2** (Etap 2); DistilBERT w S2 (Etap 3) | Zgodność z `Harmonogram.tex` |
| 2026-10-13 | NLI BiLSTM: wariant **A** (jedna sekwencja + `<sep>`) | Zgodnie z harmonogramem; prostszy IG/LIME |
| 2026-10-13 | BiLSTM embeddingi w S1b: **scratch**; GloVe/fastText w kolejnym sprincie | Domknięcie Etapu 2; porównanie embedów później |
| 2026-10-13 | BiLSTM bi-encoder (**B**) odłożony do kolejnego sprintu | Porównanie z A po #2; nie blokuje spotkania |
| 2026-10-14 | Lekki grid BiLSTM (`embed_dim`, `hidden`, `lr`, `dropout`) na val; Colab GPU | 16 trialów/task; full epochs przy retrain; `bilstm_tuning.json` |
| 2026-10-15 | Aplikacja: React (Vite + TS + Tailwind + shadcn/ui + Recharts) + FastAPI zamiast Streamlit | Docelowy kształt aplikacji widoczny od #2; postęp widać między spotkaniami |
| 2026-10-15 | Flagi funkcji per etap w `configs/config.yaml` (`app.features`: `stage`, `status`) | Jedno źródło prawdy; odblokowanie bez zmian we frontendzie |
| 2026-10-15 | Funkcje przyszłych etapów: atrapa z danymi przykładowymi + nakładka „Dostępne w Etapie X” | Pokazuje plan; dane wyraźnie oznaczone jako przykładowe |
| 2026-10-15 | Streamlit usunięty (`demo/`) | Eksplorator React ma pełen parytet funkcji |
