# Etap 3 - przenośny pakiet BiLSTM i pilot CUDA

## Gotowe artefakty

Pakiet wejściowy: `results/large/bilstm_training_input_6d352978.zip` (71160624 bajty, około 71 MB). Zawiera 139 plików: kod, konfigurację BiLSTM, podstawowe train/val/test czterech zbiorów, trzy zwarte słowniki wektorów i ich manifesty pochodzenia. Pełne archiwa GloVe/fastText, stare checkpointy i wcześniejsze wyniki nie są dołączone. Test jest dołączony na potrzeby późniejszej końcowej ewaluacji; pilot odczytuje wyłącznie train.

Notebook pilota CUDA BiLSTM został usunięty. Źródłem identyfikacji pakietu jest manifest `bilstm_training_input_manifest.json`, z osobnym hashem każdego pliku i identyfikatorem całego inwentarza. Dowód lokalnego odbioru: `results/bilstm_portable_bundle_verification.json`. Duże artefakty pozostają poza Git; świeży clone wymaga skopiowania ZIP albo ponownego zbudowania go z przygotowanych danych i wektorów. Lokalnie: `scripts/run_bilstm_gpu_pilot.py` / `scripts/package_colab_bilstm.py`.

W pakiecie ścieżki wektorów są względne, np. `resources/embeddings/fasttext_pl_300.vec`. Przepisano wyłącznie kopie w katalogu staging, bez zmiany oryginalnych manifestów i danych. Zachowano hash pełnego archiwum źródłowego, hash rozpakowanego tekstu, hash compactu oraz fingerprinty danych użytych do jego przygotowania. Budowanie odrzuca różnice danych, min_freq i zapisanej implementacji przygotowania. Bezpieczny extractor kontroluje ścieżki, dokładny inwentarz, CRC, SHA-256 i konflikt z istniejącymi plikami.

## Uruchomienie na Colabie

1. Otwórz lokalny notebook w Colabie i wybierz środowisko z GPU, np. T4. Użyj oddzielnego środowiska od trwającego XAI PolEmo2; przygotowanie tego pakietu nie zmienia ani nie zatrzymuje tamtego przebiegu.
2. W pierwszej komórce kodu wgraj jeden wskazany ZIP wejściowy. Notebook sprawdzi dostępność CUDA przed uploadem.
3. Uruchom pozostałe komórki kolejno. Kontrola ZIP odbywa się przed wykonaniem jego kodu. Zainstalowane zostaną biblioteki danych; notebook zachowuje dostarczony przez Colab torch/CUDA.
4. Ostatnia komórka automatycznie wykonuje wszystkie 15 przypadków w osobnych procesach, eksportuje wyniki i pobiera jeden ZIP. Nie trzeba ręcznie wybierać kolejnych zbiorów ani embeddingów. Jeśli worker zgłosi błąd, notebook spróbuje wyeksportować ukończone przypadki jako wynik częściowy, o ile VM nadal działa.
5. Przekaż pobrany ZIP do kontroli wyników. Poprawny pełny wynik GPU ma 15 przypadków, właściwy bundle_id, `complete: true`, `device: cuda` oraz `cuda_validated: true`. Wynik CPU lub częściowy nie zamyka kontroli CUDA.

Nie uruchamiano tego notebooka w rzeczywistym Colabie w ramach lokalnej implementacji. Zweryfikowano składnię komórek i działanie bootstrapu, w tym odrzucenie zmienionych bajtów przed wykonaniem kodu. Użytkownik później wykonał notebook na T4 i przekazał komplet 15/15. [Odbiór i pomiary CUDA](Etap3%20-%20odbior%20pilota%20CUDA%20BiLSTM.md) są zweryfikowane; lokalna implementacja nie tworzyła nowych sesji i nie ingerowała w trwający XAI.

## Co mierzy pilot

`neural/bilstm_cuda_pilot.py` wybiera 64 najdłuższe zachowane wejścia train, z remisem według kolejności wiersza. Używa pełnego słownika train i rzeczywistych wektorów, wymiaru 300, największego h i batch_size z bieżącej siatki (256 i 64), jednej warstwy, największego dropout i najmniejszego lr z siatki. Wykonuje warmup forward, a następnie trzy kroki treningowe z backwardem i Adamem. Nie ocenia jakości klasyfikacji i nie publikuje małych modeli.

CUDA jest wybierana jawnie i sprawdzana przed obliczeniami. Pomiar czasu synchronizuje urządzenie. Raportuje szczytowe allocated/reserved bytes, nazwę GPU, całkowitą pamięć, runtime CUDA, wersje bibliotek, faktyczne długości i pozycje wierszy. Piki treningu obejmują model, gradienty i pojawiające się stany Adama. Osobna kontrola gradientu XAI na dwóch długich wejściach korzysta z natywnego backwardu LSTM w eval, z nieruchomymi maskami i segmentami. Pozostałe stany optymalizatora nadal znajdują się w procesie, więc jej peak nie jest pomiarem czystej sesji inferencyjnej. To jeden gradient logitu, nie pełny koszt wielokrokowego IG, LIME lub SHAP.

Sprawdzane są skończoność lossu i gradientów, niezerowy gradient wejściowy oraz zgodność prawdopodobieństw zwykłego forwardu ze ścieżką XAI. Dla CUDA dopuszczalna tolerancja porównania to rtol 1e-4 i atol 1e-5. Fingerprinty wejść są kontrolowane przed i po jobie. Każdy przypadek działa w nowym procesie; końcowy eksport odrzuca obcy bundle_id, wariant, urządzenie lub fingerprinty niepasujące do wejścia.

Pilot obejmuje 15 przypadków: SST-2 i SNLI ze scratch/GloVe/fastText, PolEmo2 i CDSC-E ze scratch/fastText; na SNLI i CDSC-E osobno A/B. Nie obejmuje replikacji treningów, tuningu ani pełnej ewaluacji XAI. Ustawienia największego h i batcha sprawdzają konkretny aktualny protokół, nie wszystkie możliwe przyszłe konfiguracje.

## CLI

Nowy pakiet, bez nadpisywania istniejącego archiwum:

```bash
uv run --no-sync python scripts/package_colab_bilstm.py \
  --output results/large/bilstm_training_input_new.zip
```

Bezpieczne rozpakowanie do nowej lokalizacji:

```bash
uv run --no-sync python scripts/package_colab_bilstm.py \
  --extract results/large/bilstm_training_input_6d352978.zip \
  --destination /tmp/bilstm-input
```

W środowisku z wymaganymi zależnościami, po przejściu do rozpakowanego katalogu:

```bash
python scripts/run_bilstm_gpu_pilot.py --all
python scripts/package_colab_bilstm.py --export-pilot --output /content/bilstm_pilot_outputs.zip
```

`--device cpu` jest dostępne wyłącznie jako jawna diagnostyka transportu i logiki. Takie wyniki nie mają pików CUDA i nie mogą uzyskać `cuda_validated: true`. Wyniki jobów są zapisywane pod `results/bilstm_gpu_pilot/<bundle_id>/`. Koordynator zapisuje podsumowanie po kolejnych ukończonych przypadkach; exporter może zapisać zgodny częściowy zestaw. Nie oznacza to automatycznego zewnętrznego backupu podczas utraty VM.

## Lokalna weryfikacja

Zbudowano i ponownie zweryfikowano rzeczywisty ZIP oraz rozpakowano go poza pierwotnym katalogiem źródeł. W tej kopii wykonano diagnostykę CPU dla SNLI/B/fastText i CDSC-E/B/fastText, używając rzeczywistych compactów i dużych ustawień pilota. Oba przypadki przeszły kontrolę gradientów i zgodności predykcji. Ich eksport ma 2/15 jobów, `complete: false` i `cuda_validated: false`; odczyt ZIP przez `verified_archive` także przeszedł. Nie przedstawiamy tego pliku jako wyniku GPU.

Testy `tests/test_bilstm_bundle.py` obejmują zmianę katalogu, nienadpisanie oryginalnych manifestów, względne ścieżki, wykrywanie zmienionego compactu, odrzucenie starego dowodu danych, odrębny status CPU, kontrolę eksportu częściowego oraz notebookowy bootstrap. Bezpośredni worker potwierdzono także przy nieobecnych plikach val/test w fixture; normalna komenda pakietowa wymaga ich obecności i zgodności jako elementów pełnego inwentarza.

Kontrola końcowa: `uv run --no-sync pytest -q` - 684 passed, 8 skipped (CUDA). Ruff dla nowych plików Python i `git diff --check` bez błędów.

## Granica tego pakietu

Pakiet wejściowy jest przenośny. Historie już wykonanych treningów nie są jeszcze przenośnym mechanizmem wznowienia między różnymi VM, a notebook nie jest kontrolerem dużych treningów. Pilot CUDA i VRAM zostały odebrane. [Nowy pakiet i notebook 08](Etap3%20-%20trwaly%20postep%20treningow%20BiLSTM.md) wdrażają trwały eksport i wznowienie ukończonych prób poza VM; stary ZIP opisany tutaj zachowuje zakres pilota. Nie należy uruchamiać całej dużej macierzy, zakładając, że ten krótki notebook zapewnia jej zewnętrzne checkpointy.

Oczekiwanie na komplet wcześniejszych wyników XAI PolEmo2, SNLI i CDSC-E pozostaje oddzielnym zadaniem. Zbudowanie tego pakietu nie kończy tamtych ewaluacji.
