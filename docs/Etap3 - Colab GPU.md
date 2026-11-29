# Etap 3 - sprawdzenie CUDA w Colabie

Notebook Colab stage3 GPU został usunięty. Kontrola poprawności (gradienty BiLSTM / IG na czterech checkpointach) jest historycznie udokumentowana poniżej.

Stan: użytkownik wykonał przebieg na Tesli T4. Archiwum wynikowe przeszło lokalną weryfikację; 77 testów zakończyło się sukcesem, bez błędów i skipów, w tym test backward CUDA. Dowody: [weryfikacja importu](../results/gpu_checks/import_verification.json), [raport IG CUDA](../results/gpu_checks/ig_verification_cuda.json) i [raport testów](../results/gpu_checks/cuda_tests.xml). Odtworzenie lokalne: `scripts/verify_ig.py` i `scripts/package_colab_stage3.py`.

## Przygotowanie lokalne

```bash
uv run python scripts/package_colab_stage3.py
```

Powstaje `results/large/stage3_gpu_input.zip`: kod z katalogami `explain/` i `eval/`, konfiguracja, metadane zależności, testy oraz cztery checkpointy. Archiwum nie zawiera datasetów ani `.env`. Manifest `stage3_bundle_manifest.json` opisuje dokładne bajty każdego pliku i rewizję Git. Po zmianach kodu paczkę należy zbudować ponownie.

## Uruchomienie w Colabie

1. W środowisku CUDA wgraj `stage3_gpu_input.zip` i rozpakuj do katalogu projektu.
2. Zainstaluj zależności z `pyproject.toml` (zachowaj wersję Torch z runtime).
3. Uruchom testy CUDA (w tym `test_cuda_eval_backward_without_enabling_dropout` bez skipa) oraz `scripts/verify_ig.py --device cuda --compare-cpu`.
4. Wyeksportuj wyniki przez `scripts/package_colab_stage3.py --export`.

Brak CUDA zatrzymuje pracę. Nie ma automatycznego przejścia na CPU oznaczonego jako GPU. Jeżeli runtime wygaśnie lub komórka zgłosi błąd, nie traktujemy częściowych wyników jako zakończonej kontroli.

## Co jest zapisywane

Wyniki tego notebooka trafiają do `results/gpu_checks/`, oddzielnie od istniejących raportów CPU:

- `ig_verification_cuda.json`: urządzenie, wersje, predykcje, atrybucje, target, błędy zupełności i porównania CPU/GPU.
- `ig_verification_cuda_run.json` i `runs/<run_id>/`: manifest przebiegu, fingerprinty wejść, kopia źródeł i zapisane artefakty.
- `figures/ig_completeness_cuda.png`: kontrola zupełności względem liczby kroków.
- `cuda_tests.xml` i `cuda_tests.log`: wynik faktycznego uruchomienia testów.

Eksport sprawdza przejście testów bez skipów, wszystkie cztery modele, porównanie CPU/GPU, status runu, zgodność manifestów oraz hashe raportu i figury. Archiwum zawiera również własny manifest plików i manifest paczki wejściowej. Checkpointy nie są eksportowane jako zamienniki lokalnych modeli.

## Powrót do projektu

Przekaż pobrany `stage3_gpu_outputs.zip` do lokalnej weryfikacji. Przed oznaczeniem CUDA jako sprawdzonego należy skontrolować jego manifest i raporty oraz zgodność fingerprintów checkpointów z lokalnymi plikami. Wyniki po weryfikacji można zachować pod osobną ścieżką `results/gpu_checks/`; nie zastępują dotychczasowych wyników CPU ani modeli.

Sam kod notebooka, lokalne testy eksportera i wykonanie runnera na CPU nie potwierdzają działania GPU. Bieżące potwierdzenie pochodzi z wykonanego notebooka i zweryfikowanego importu. Dotyczy wskazanych checkpointów, przykładów i środowiska; nie zastępuje pełnych eksperymentów ani testów przyszłych modeli.

## Interfejsy do odtworzenia

```bash
# W runtime CUDA, w katalogu projektu:
python scripts/verify_ig.py --device cuda --compare-cpu --results-dir results/gpu_checks
python scripts/package_colab_stage3.py --export --output /content/stage3_gpu_outputs.zip

# Lokalny smoke test CPU do nowego katalogu, bez nadpisania starych raportów:
uv run python scripts/verify_ig.py --device cpu --results-dir /tmp/xai-ig-cpu-check --steps 2
```

Eksport wymaga także raportu `cuda_tests.xml` tworzonego przez komórkę testową notebooka. Wywołanie samego runnera nie zastępuje tego testu.
