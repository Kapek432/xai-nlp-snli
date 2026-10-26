# Etap 3 - sprawdzenie CUDA w Colabie

Notebook: [04_colab_stage3_gpu.ipynb](../notebooks/04_colab_stage3_gpu.ipynb). Sprawdza gradienty BiLSTM i Integrated Gradients na czterech istniejących checkpointach SST-2, SNLI, PolEmo i CDSC-E. To kontrola poprawności, bez treningu i bez pełnej ewaluacji wierności.

Stan: użytkownik wykonał notebook na Tesli T4. Archiwum wynikowe przeszło lokalną weryfikację; 77 testów zakończyło się sukcesem, bez błędów i skipów, w tym test backward CUDA. Dowody: [weryfikacja importu](../results/gpu_checks/import_verification.json), [raport IG CUDA](../results/gpu_checks/ig_verification_cuda.json) i [raport testów](../results/gpu_checks/cuda_tests.xml). Poniższa instrukcja służy odtworzeniu przebiegu.

## Przygotowanie lokalne

```bash
uv run python scripts/package_colab_stage3.py
```

Powstaje `results/large/stage3_gpu_input.zip`: kod z katalogami `explain/` i `eval/`, konfiguracja, metadane zależności, testy oraz cztery checkpointy. Archiwum nie zawiera datasetów ani `.env`. Manifest `stage3_bundle_manifest.json` opisuje dokładne bajty każdego pliku i rewizję Git. Po zmianach kodu paczkę należy zbudować ponownie.

## Uruchomienie w Colabie

1. Otwórz `notebooks/04_colab_stage3_gpu.ipynb` w Colabie i wybierz runtime z GPU.
2. Uruchamiaj komórki kolejno. Gdy pojawi się upload, wgraj `stage3_gpu_input.zip`.
3. Notebook sprawdzi CUDA i hashe plików, rozpakowuje projekt do nowego katalogu oraz instaluje zależności z `pyproject.toml`, zachowując dokładną wersję Torch dostarczoną w runtime. Nie kontynuuj po błędzie instalacji.
4. Testy muszą przejść; `test_cuda_eval_backward_without_enabling_dropout` ma być wykonany bez skipa. Notebook zachowuje raport JUnit i log.
5. Runner wykonuje IG own/Captum na GPU i porównuje predykcje oraz atrybucje z CPU przy tej samej klasie docelowej. Przykłady i kroki całkowania pochodzą z configu.
6. Obejrzyj podsumowanie oraz figurę i pobierz `stage3_gpu_outputs.zip` z ostatniej komórki.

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
