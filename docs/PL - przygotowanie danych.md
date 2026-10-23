# Polski: przygotowanie danych (etap 1)

Rejestr `common/tasks.py` rozdziela język, zadanie, dataset i etykiety. Dostępne adaptery:

- `polemo2`: `allegro/klej-polemo2-in`, cztery klasy: negative=0, positive=1, neutral=2, ambiguous=3.
- `cdsc_e`: `allegro/klej-cdsc-e`, entailment=0, neutral=1, contradiction=2.

W obu zachowujemy oficjalne splity train/validation/test, zapisane jako train/val/test. Nazwa pola `sentence` w PolEmo nie oznacza, że opinia jest pojedynczym zdaniem.

## Uruchomienie

Rewizje są już przypięte w konfiguracji: PolEmo `9843af31facd613eb091deaa4141df4331d4f918`, CDSC `3baec930b2f10cc837af55dcbbeab240c6643ad2`. Alternatywny pełny SHA można podać przez `--revision`; skrypt odrzuca nazwę gałęzi `main` i skrócony hash. W tym checkoutcie splity już istnieją i ich ponowne przygotowanie zostanie bezpiecznie odrzucone.

```bash
uv run python scripts/prepare_polish_data.py --help
uv run python scripts/prepare_polish_data.py --dataset polemo2
```

CDSC-E wymaga uprzedniego audytu kierunku pary. Definicja „b entails a” w publikacji i przykłady w karcie nie są wystarczającym dowodem poprawności automatycznego mapowania kolumn. Po sprawdzeniu danych wybierz jawnie kolumnę przesłanki:

```bash
# Audyt w docs/CDSC-E - audyt kierunku.md potwierdził B jako przesłankę:
uv run python scripts/prepare_polish_data.py --dataset cdsc_e --premise-column sentence_B
```

Wybór jest zapisywany w metadanych. Adapter nie interpretuje przekazanej opcji jako potwierdzenia ukończenia audytu.

## Wyniki i ochrona danych

W `data/processed/<dataset>/` powstają pliki Parquet train, val, test, test_explain, test_explain_slow oraz `summary.json`. Każdy przykład ma ID zależne od datasetu, splitu i pozycji w przypiętej rewizji; CDSC zachowuje dodatkowo źródłowy `pair_ID`.

Nowe przygotowania mają domyślnie do 1000/250 przykładów (ustawienia w configu), są deterministyczne, proporcjonalne do klas i zagnieżdżone; każda obserwowana klasa ma przynajmniej jeden przykład. Gdy cały split jest mniejszy, zachowujemy go w całości. Zbyt mała próbka, by objąć wszystkie obserwowane klasy, powoduje błąd.

Sprawdzamy niepuste teksty, znane etykiety, wszystkie klasy w treningu i brak identycznych wejść między splitami. Dla NLI kontrola dotyczy całej pary — nie dowodzi rozłączności pojedynczych zdań ani obrazów źródłowych.

Zapis następuje po walidacji wszystkich splitów, przez katalog tymczasowy. Istniejący katalog datasetu nie jest nadpisywany. Dla kolejnej wersji wskaż inny katalog nadrzędny przez `--output`, np. `--output data/processed/polish-v2`. Dane SST-2/SNLI i istniejące modele nie są zmieniane.

Summary zawiera źródło i rewizję, label mapping, mapowanie kolumn, seed, liczebności klas oraz SHA-256 każdego pliku Parquet. Nie zapisuje tymczasowych ani maszynowych ścieżek bezwzględnych.

## Licencje i ograniczenia

PolEmo ma sprzeczne informacje o licencji w nagłówku i treści karty Hub; przed redystrybucją trzeba sprawdzić warunki konkretnej dystrybucji źródłowej. Nie odwracamy plus/minus na podstawie błędnej tabeli opisowej — mapowanie wynika z nazw źródłowych etykiet. CDSC-E karta podaje CC-BY-NC-SA-4.0.

Etap 2 dodaje trening i działający wybór danych PL w UI:

```bash
uv run python scripts/train_polish_baselines.py --dataset polemo2
uv run python scripts/train_polish_baselines.py --dataset cdsc_e
```

Skrypt weryfikuje SHA-256 przygotowanych splitów, zapisuje niezależny przebieg w `results/runs/` i publikuje checkpointy `models/baselines/polemo2_tfidf_lr.joblib`, `cdsc_e_tfidf_lr.joblib`, `cdsc_e_hypothesis_only_tfidf_lr.joblib`. Pliki `results/<dataset>_baseline_metrics.csv` i `results/<dataset>_baseline_report.json` zawierają accuracy, macro/weighted-F1, seed/run_id, wyniki klasy większościowej, macierze pomyłek i metryki poszczególnych klas. Trening nie uruchamia tuningu; używa jawnych domyślnych parametrów z konfiguracji. Kolejny trening zachowuje stary run i aktualizuje kanoniczne pliki tylko dla wybranego datasetu.

API udostępnia katalog `/api/datasets` oraz pola `dataset_id`, `task_type`, `language` w modelach, predykcjach i metrykach. Pole `task` pozostaje ID datasetu. Katalog opisuje zakres, a gotowość checkpointów wynika z `/api/models`.

W eksploratorze wybierz Polski -> Sentyment/NLI -> dataset -> model. Zmiana datasetu lub modelu czyści pole tekstowe i poprzednie wyniki. Są cztery etykiety PolEmo, polskie przykłady i atrybucje LR. Strona wyników ma filtry języka, datasetu i runu oraz macro-F1 obok accuracy. Przycisk „Odśwież modele/wyniki” wczytuje stan po nowym treningu.

Etapy 1–2 przetestowano na rzeczywistych danych i lokalnych checkpointach. Wyniki i ograniczenia: [TF-IDF PL — pierwsze wyniki](PL%20-%20wyniki%20TF-IDF.md). BiLSTM PL ma [notebook Colab](PL%20-%20BiLSTM%20Colab.md) oraz [zweryfikowane wyniki pełnych treningów](PL%20-%20wyniki%20BiLSTM.md). Pełny zakres: [plan rozszerzenia](Plan%20rozszerzenia%20PL.md).

Aktualizacja zakresu: dotychczasowe lokalne próbki 200/50 pozostają pilotażem. Pełne próbki 722/250 dla PolEmo i 1000/250 dla CDSC-E wymagają osobnego przygotowania, np. z `--output data/processed/polish-full-v1`, oraz jawnej konfiguracji ścieżek kolejnych runów. Ta zmiana nie regeneruje istniejących danych i nie aktualizuje historycznych metryk.
