# TF-IDF PL i integracja UI — etap 2

Zakres zaakceptowany 19.10.2026: neutralne tryby modeli, rzeczywisty trening TF-IDF PL oraz wybór języka/datasetu w eksploratorze i wynikach. Branch `codex/polish-extension`, dalsza realizacja w bieżącym checkoutcie.

- [x] `TfidfLogRegBaseline`: text/pair/hypothesis + jawny dataset, zgodność dawnych checkpointów i testy czterech klas/segmentów.
- [x] `baselines/polish_training.py`, `scripts/train_polish_baselines.py`: walidacja przygotowanych danych, run manifest, checkpointy i metryki oddzielnie per dataset, majority baseline i metryki klasowe.
- [x] Rzeczywisty PolEmo: przypięcie rewizji, audyt i trening. CDSC: audyt kierunku minimum 20 par wynikania przed przygotowaniem i treningiem; przy niespójności zapisujemy przeszkodę zamiast zgadywać.
- [x] API/config: modele i przykłady PL, odczyt oddzielnych plików metryk PL, zachowanie EN.
- [x] UI: język -> zadanie -> dataset, cztery klasy, tekst/pary na podstawie metadanych, reset kontekstu i ukrycie spóźnionych wyników; filtry datasetu i runu na stronie wyników.
- [x] Testy backendu i logiki selekcji UI, build/lint, manualne sprawdzenie aplikacji i aktualizacja instrukcji/statusu.

Nie zmieniamy dotychczasowych wyników ani treningów EN. Brak checkpointu PL jest widoczny jako brak checkpointu, nie jako gotowy wynik. Pozostałe metody XAI i BiLSTM PL pozostają następnymi etapami pełnego planu.

Wykonano 19.10.2026: rzeczywiste splity PolEmo 5783/723/722 oraz CDSC 8000/1000/1000, treningi TF-IDF, majority baseline, raporty klasowe i UI EN/PL. Weryfikacja: 78 testów backendu, 8 frontendu, build UI i ruff przeszły. Lint UI kończy się powodzeniem z trzema istniejącymi ostrzeżeniami Fast Refresh w komponentach ui/button, ui/badge i ui/tabs. Rzeczywiste modele sprawdzono przez API oraz w przeglądarce: predykcja PolEmo, NLI CDSC i przełączanie kontekstu bez starych wyników; wyniki obu datasetów PL wyświetlają poprawne liczby. Niezależny przegląd kodu nie znalazł konkretnych regresji.
