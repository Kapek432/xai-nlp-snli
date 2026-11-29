# Etap 3 - trwały postęp treningów BiLSTM

## Pakiet do pełnych treningów

Nowy ZIP: `results/large/bilstm_training_durable_2019c109.zip` (71186029 bajtów, około 71 MB). Identyfikator: `41462daecf32ee5a688cdb97b98e01936e2d944d4a55c1ff1f907dc210dab48a`. Notebook treningowy Colab został usunięty; lokalnie: `scripts/run_colab_bilstm_training.py` / kontroler backupów. Stary ZIP pilota zachowuje swój zakres; do pełnych treningów używamy nowego ZIP z kontrolerem.

W paczce zachowano importowany, zgodny pilot CUDA 15/15 jako `resources/bilstm_cuda_readiness.json`. Jego fingerprinty danych, konfiguracji, modeli i ścieżki gradientowej zgadzają się z nową paczką. Dodanie kontrolera backupów nie zmieniło tych obliczeń, dlatego nie wymagamy ponowienia pilota tylko z powodu nowego mechanizmu zapisu. Przed treningiem kontroler sprawdza GPU, torch/CUDA i zgodność tych wejść. Modelowe pomiary T4 pozostają w [raporcie pilota](Etap3%20-%20odbior%20pilota%20CUDA%20BiLSTM.md).

Notebook domyślnie realizuje wszystkie cztery zbiory i 15 wariantów. To 240 prób tuningu (15 × 16) i 45 końcowych treningów (15 × seedy 42/43/44), łącznie 285 ukończonych jobów oraz 15 selekcji walidacyjnych. Czas pięciominutowego pilota nie jest estymacją czasu tej macierzy. Budżety epok, siatka, wymiary, seedy oraz rozdzielenie train/val/test pozostają zgodne z konfiguracją.

## Jak uruchomić i wznowić

1. W nowym środowisku Colaba z T4 otwórz notebook 08. Nie zatrzymuj istniejącego XAI PolEmo2 na potrzeby tego przygotowania.
2. Zamontuj swój Google Drive z komórki notebooka i wgraj nowy ZIP `bilstm_training_durable_2019c109.zip`.
3. Wykonaj komórki kolejno. Bootstrap sprawdza ZIP, a kontroler automatycznie odtwarza zgodny postęp z Drive i kontynuuje brakujące próby, seedy i warianty. Domyślnie nie przełączamy ręcznie zbiorów ani faz.
4. Backup jest zapisywany w `/content/drive/MyDrive/xai_bilstm_training/<bundle_id>/`. Na kolejnej VM użyj tego samego ZIP, tego samego Drive i tej samej ścieżki bazowej. Przypadkowa nazwa katalogu rozpakowania na `/content` nie wpływa na identyfikatory modeli.
5. Po zakończeniu notebook pobiera mały JSON indeksu. Zachowaj na Drive również cały katalog `objects/`: JSON wskazuje checkpointy, ale sam nie zawiera wag.

Jedna instancja kontrolera zapisuje do danego katalogu backupu. Nie uruchamiaj równolegle dwóch kontrolerów na tym samym indeksie. Kontrola zmiany head wykrywa obcy zapis i zatrzymuje pracę; nie jest protokołem rozproszonego współbieżnego scalania. Wznowienie jest automatyczne po ponownym uruchomieniu notebooka, nie w trakcie całkowicie odłączonej VM.

Zainstalowane przez notebook wersje bibliotek danych są przypięte do odebranego pilota, a torch/CUDA pozostają z obrazu Colaba i są sprawdzane. Każdy run zapisuje Python, wersje bibliotek, GPU, ustawienia numeryczne oraz liczbę wątków. Zmiana tego środowiska przy istniejących wynikach blokuje kontynuację, zamiast po cichu mieszać różne konteksty. Kontroler uruchamia 4 wątki PyTorch i 1 inter-op. W razie błędu runtime należy odtworzyć zapisane środowisko lub przygotować jawnie nowy eksperyment.

## Co jest trwałe

Po każdej ukończonej próbie tuningu i każdej końcowej replikacji kontroler zapisuje immutable ZIP w `objects/<sha256>.zip`. Archiwum obejmuje manifest, wynik, snapshot źródeł i dokładnie jedną kopię checkpointu. Opublikowana lokalna kopia checkpointu jest odtwarzana z tego samego zweryfikowanego pliku. Nie wysyłamy całej wcześniejszej kolekcji modeli przy każdym zapisie.

Indeks `latest.json` wskazuje wszystkie zapisane obiekty, a `previous.json` zachowuje poprzedni kompletny indeks metadanych. Payloady są przyrostowe i pozostają wspólne dla obu indeksów; to nie dwie pełne kopie wszystkich wag. Zapis pliku obiektu i indeksów obejmuje flush/fsync i odczyt kontrolny. Suma rozmiarów zapisanych obiektów jest raportowana jako `stored_bytes`. Folder z backupem musi mieć miejsce na rosnącą kolekcję modeli; kontroler nie usuwa starych obiektów automatycznie.

Przed następnym treningiem backup musi się udać. Błąd zapisu, brak miejsca, zmiana indeksu lub zły hash zatrzymują kolejkę. Jeśli lokalny job już się ukończył, lecz jego backup się nie udał, nie zamykaj dostępnej VM przed usunięciem przyczyny i ponowieniem zapisu. Ukończone lokalne wyniki są sprawdzane i zapisywane przed podjęciem kolejnych obliczeń.

Wznowienie działa na granicy ukończonych prób. Przerwana próba rozpoczyna się od początku z nowym run_id; stan optymalizatora wewnątrz epoki nie jest jeszcze checkpointowany. Pozostałe ukończone próby i seedy są zachowywane. Indeksy odnoszą się do jednej niezmiennej paczki; użycie innego ZIP tworzy odrębny namespace i nie konwertuje starszych wyników.

## Odtwarzanie i integralność

W runnerze zapisano `storage_schema=2`. Ścieżki wektorów, historii i checkpointów są przechowywane względem projektu. Absolutne ścieżki są rozwiązywane dopiero do wykonania w bieżącej VM. Kontekst eksperymentu zawiera dane, wektory, parametry, źródła i runtime, bez zależności od lokalnej nazwy katalogu. Starsze definicje z absolutnymi ścieżkami nie są przepisywane i nie są przedstawiane jako zgodne z nową przestrzenią wyników.

Restore sprawdza wszystkie zdalne ZIP-y i ich dokładny inwentarz przed tworzeniem lokalnych artefaktów. Odtwarza dane w katalogu staging, sprawdza kompletność historii, snapshoty kodu i wyniki, odbudowuje opublikowane ścieżki wag i indeksy, a selekcję ponownie wiąże z pełną siatką prób i wynikami val. Weryfikuje zwycięzcę oraz regułę remisu. Sprawdza konflikty z istniejącymi plikami przed promocją pierwszego pliku. Inne istniejące bajty nie są nadpisywane.

Uszkodzony obiekt, brakujące pliki lub cofnięty indeks powodują zatrzymanie. Poprzedni indeks pozostaje materiałem do jawnej kontroli odzyskiwania; nie wybieramy automatycznie starszego postępu po błędzie sum kontrolnych. Do ręcznego odbioru ukończonych modeli można użyć tego samego mechanizmu offline, bez uruchamiania treningu i bez lokalnej karty CUDA:

```bash
python scripts/restore_bilstm_training.py \
  --project-root /path/to/extracted-same-input \
  --backup-dir /path/to/copied-xai_bilstm_training
```

Ścieżka backup-dir wskazuje katalog bazowy, wewnątrz którego znajduje się folder bundle_id. Do odbioru potrzebne są `latest.json`, `previous.json` i `objects/`; nie wystarczy pobrany pojedynczy JSON. Odtworzenie artefaktów offline nie oznacza możliwości wznowienia treningu GPU na innym runtime.

## Kontroler CLI

W rozpakowanym projekcie na Colabie:

```bash
python -u scripts/run_colab_bilstm_training.py \
  --backup-dir /content/drive/MyDrive/xai_bilstm_training
```

Opcjonalne `--datasets sst2` ogranicza jawnie zakres tego uruchomienia do wybranego zbioru. Domyślnie wykonywana jest pełna macierz. `--max-new-jobs 1` jest opcją diagnostyczną i nie jest wymagane w notebooku. Zakończenie takiej ograniczonej paczki ma status częściowy. CPU wymaga jawnego `--device cpu`; diagnostyki CPU mają odrębny runtime i nie należy zapisywać ich do katalogu rzeczywistych wyników CUDA.

## Weryfikacja

Testy obejmują dokończenie tuningu i finalnego seedu przez trzy różne katalogi VM, zachowanie oryginalnego run_id, brak ponownego treningu ukończonych prób, pojedynczą kopię wag w obiekcie, zgodność selekcji, uszkodzony ZIP, zmienione dane, obcy zapis indeksu i zatrzymanie na błędzie backupu. Zaktualizowano również dotychczasowe testy runnera pod jawny format ścieżek względnych.

Osobno wykonano `scripts/verify_bilstm_resume.py`: trzy świeże procesy Pythona i trzy różne katalogi wejściowe. Na małych syntetycznych danych CPU liczba ukończonych jobów wzrosła 1 → 2 → 9, a pierwszy obiekt pozostał identyczny. Osiągnięto komplet trzech embeddingów testowego SST-2: po dwie próby i jednej końcowej replikacji. Dowód: `results/bilstm_training_resume_verification.json`; artefakty i logi zachowano w `results/large/bilstm_resume_selftest/`. To test przepływu i integralności, nie pomiar naukowej jakości modeli.

Rzeczywisty nowy ZIP z pełnymi danymi i wektorami zbudowano, zweryfikowano i rozpakowano w osobnym katalogu: `results/bilstm_durable_bundle_verification.json`. Składnia komórek notebooka 08 została sprawdzona. Na etapie przygotowania paczki nie uruchamiano jeszcze pełnych treningów przez Google Drive w rzeczywistym Colabie; ówczesny test trwałego storage korzystał z lokalnego katalogu poza katalogami VM. Późniejszy odbiór rzeczywistych treningów opisano poniżej. Wcześniejszy pilot tensorowy T4 15/15 pozostaje odebrany i zgodny.

Kontrola końcowa: `uv run --no-sync pytest -q` - 695 passed, 8 skipped (CUDA). Ruff dla zmienionych plików Python i `git diff --check` przeszły.

## Odbiór pełnych treningów

Odebrano kompletny backup z rzeczywistego Colaba/Drive: 300 archiwów, 4883552222 bajtów, 285 ukończonych treningów i 15 selekcji. Każdy z 15 wariantów zawiera 16 prób tuningu oraz końcowe seedy 42/43/44. Pełne odtwarzanie offline zakończyło się kodem 0: sprawdzono wejściowy ZIP, inwentarze i sumy archiwów, snapshoty kodu, wyniki, wagi oraz powiązania selekcji ze wszystkimi próbami i zwycięzcą na val. Potwierdzono, że wyniki testowe są zapisane tylko dla 45 treningów końcowych.

Wyniki i modele odtworzono w odizolowanej kopii dokładnego wejścia `results/large/bilstm_training_received_41462daecf32/`. Ścieżki checkpointów w wynikach są względne wobec tego katalogu. Nie nadpisano bieżących modeli ani źródeł projektu i nie wykonywano ponownie treningów. Duże artefakty pozostają poza Git. Dowód odbioru i pełna macierz: [bilstm_training_import_verification.json](../results/bilstm_training_import_verification.json). Jest to weryfikacja integralności i kompletności, bez ponownego wykonania predykcji i bez oceny jakości naukowej.

## Następny krok

Porównanie 45 modeli i diagnostyka 15 checkpointów seedu 42 są gotowe: [raport porównania](Etap3%20-%20porownanie%20treningow%20BiLSTM.md). Przed pełną ewaluacją IG rozwiązać brak zbieżności PolEmo2 scratch i sprawdzić budżet integracji na większej próbce. Następnie wykonać pełną ewaluację XAI nowych modeli i integrację z aplikacją. Wcześniejsze eksperymenty XAI Transformerów są osobnym zakresem; odbiór treningów BiLSTM nie zamyka ich kompletności.

Diagnostyka numeryczna została wykonana: [raport ścieżki IG](Etap3%20-%20diagnostyka%20sciezki%20IG%20BiLSTM.md). Pierwszy przypadek PAD został rozwiązany adaptacyjnie, ale długi tekst nadal wyczerpuje precyzję float64. Następny krok to walidacja jawnego wariantu IG i kontrolowane raportowanie niepowodzeń przed pełnym benchmarkiem.

Przygotowano [zamrożoną walidację protokołu IG](Etap3%20-%20walidacja%20protokolu%20IG%20BiLSTM.md): 24 wejścia val, 45 modeli, 540 przypadków PAD/UNK, limity kosztu i wznowienie po każdym przypadku. Sprawdzono dwa przypadki oraz odczyt statusu; pełna walidacja pozostaje do wykonania.

Pełną walidację 540 przypadków zakończono i zweryfikowano: [analiza PAD/UNK i limitów całkowania](Etap3%20-%20analiza%20walidacji%20IG%20BiLSTM.md). Kolejny krok to odrębny pilot zwiększonego budżetu architektury B; 196 z 201 niepowodzeń dotyczy wyłącznie nieosiągniętej tolerancji estymatora. Treningi pozostają kompletne.

[Odrębny pilot budżetu IG](Etap3%20-%20pilot%20budzetu%20IG%20BiLSTM.md) zakończono: większy limit pomógł w dwóch przypadkach CDSC-E, ale nie zapewnił gotowości SNLI w limicie czasu. Treningów i pełnej walidacji nie powtarzano. Dalsza kalibracja IG wymaga ograniczonego porównania reguł lub jawnego praktycznego wariantu protokołu, nie kolejnego masowego podnoszenia limitu.

[Odrębny pilot Gaussa-Legendre’a](Etap3%20-%20pilot%20Gaussa%20IG%20BiLSTM.md) zakończono: 4/4 przypadki spełniły nowe robocze kontrole, bez timeoutów. Kryterium estymatora Simpsona 1e-5 nie dotyczy stałej reguły; wcześniejszych werdyktów nie przepisano. Kolejny krok to walidacja kandydata na 90 przypadkach B ze wszystkimi seedami i wariantami, bez zmiany kohorty val.

Przygotowano i uruchomiono [walidację Gaussa na 90 przypadkach B](Etap3%20-%20walidacja%20Gaussa%20B%20BiLSTM.md): cztery wyniki przejęto z pilota bez ponownych obliczeń, a 86 nowych pomiarów realizuje kolejka z checkpointami i odczytem statusu w trakcie pracy. Wyniki końcowe pozostają do zebrania i analizy; protokół nie jest automatycznie zatwierdzany.

[Pełna analiza 90 przypadków B](Etap3%20-%20analiza%20Gaussa%20B%20BiLSTM.md) jest gotowa: 48/90 spełnia kryteria, 42 przekracza próg stabilności, a 2 także próg zupełności przy 1024 punktach. Odrzucono bezwarunkowe przyjęcie stałej konfiguracji 256/1024. Wymaganie kwalifikacji IG dla nowych modeli pozostaje otwarte; nie powtarzano treningów i nie uruchamiano automatycznie kolejnej serii.
