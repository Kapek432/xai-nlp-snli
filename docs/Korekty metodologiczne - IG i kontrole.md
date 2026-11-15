# Korekty metodologiczne i kontrola IG

W raporcie poprawiono opis addytywności atrybucji, pełnego rankingu LIME, heurystycznej redukcji signed_max i porównywania różnych skal wyjścia. Nowe wyniki obejmują kontrolę długości H4, audyt źródłowych zdań SST-2 oraz błędy zupełności historycznego IG na wszystkich 3000 przypadkach głównej próby. Historyczne checkpointy i publikacje pozostają punktem odniesienia. Pełne przeliczenie zbieżności IG na GPU jest przygotowane, ale jeszcze niewykonane.

## Wykonane analizy

- `results/snli_h4_length_controls.json` i `results/cdsc_e_h4_length_controls.json`: 250 par na zbiór, checkpoint 42, 13 konfiguracji metod, wszystkie pary i osobne klasy. Częściowa korelacja Spearmana kontroluje rangi widocznych długości obu segmentów i klasę. Bootstrap ponownie dopasowuje kontrolę w każdym losowaniu. Zależność IG na SNLI osłabła do -0,052 z przedziałem obejmującym zero; w CDSC-E pozostaje ujemna (-0,220).
- `results/sst2_source_audit.json`: dopasowano 60 388/60 610 rekordów train, 6722/6739 val oraz 872/872 test. Wspólne źródłowe drzewa train/val są potwierdzone; wszystkie zdania lokalnego testu pochodzą z oryginalnego dev i nie występują jako poddrzewa oryginalnego train. Zmiana historycznych splitów wymagałaby nowych treningów. Źródła, sumy SHA-256 i wieloznaczność są zapisane w wynikach.
- `results/transformer_ig_historical_numerics.json`: błąd sumy wkładów dla IG-50 na 12 checkpointach, po 250 wejść. Mały błąd sumy nie potwierdza stabilności poszczególnych słów.

Odtworzenie z lokalnych danych i archiwów:

```bash
uv run python -m scripts.analyze_h4_lengths --dataset snli
uv run python -m scripts.analyze_h4_lengths --dataset cdsc_e
uv run python -m scripts.audit_sst2_sources
uv run python -m scripts.package_transformer_ig_audit
uv run python -m scripts.summarize_historical_ig
```

## Colab z GPU

Notebook: `notebooks/10_colab_transformer_ig_audit.ipynb`. Paczka: `results/large/transformer_ig_audit_input.zip`. Zawiera 12 checkpointów, zamrożone kohorty, zweryfikowane referencje historyczne 156 konfiguracji i źródła obliczeń. Nie wymaga ponownego treningu ani pobierania modeli z Hugging Face.

1. Wgraj lokalny plik `results/large/transformer_ig_audit_input.zip` do głównego folderu MyDrive albo `MyDrive/xai_ig_audit/input`, zachowując nazwę pliku.
2. Otwórz notebook na Colabie, wybierz GPU i wykonaj komórki od początku. Pierwsza komórka kodu zamontuje Drive i kolejno sprawdzi główny folder MyDrive, `xai_ig_audit/input` i `xai_ig_audit`, kończąc po pierwszym trafieniu. Nie przeszukuje całego Drive. Dla innej lokalizacji ustaw `INPUT_PATH` lub wpisz ścieżkę względną w odpowiedzi na pytanie komórki. Google Drive przechowuje również postęp i wyniki.
3. W komórce „Wybór zbiorów do uruchomienia” zaznacz potrzebne zbiory i wykonaj ją. Odznacz zbiory już ukończone; pilot i pełna pętla ominą je bez przeglądania ich JSON-ów. Po testach i pilocie uruchom pełne obliczenia. Postęp jest zapisywany po każdym przykładzie na Drive. Przy restarcie ponów konfigurację, przygotowanie i obliczenia; zgodne rekordy będą pominięte.
4. Gdy wszystkie cztery zbiory są ukończone, ostatnia komórka tworzy i sprawdza ZIP wyników na Drive, uwzględniając także wyniki wcześniejszych partii. Pełny protokół to 12 checkpointów razy 250 wejść razy dwie skale, łącznie 6000 warunków. Kryteria i wersje środowiska są zapisywane z wynikami.

Drabina Gaussa obejmuje 32-2048 punktów. Kryteria obejmują błąd zupełności na dwóch kolejnych poziomach, stabilność wektora słów oraz identyczność top-k dla pięciu progów. Odrzucone numerycznie przypadki pozostają zapisane. Kryteria nie są dobierane do wierności. Kontrasty po selekcji mogą dotyczyć niereprezentatywnego podzbioru i wymagają przeglądu wykluczeń. Przedziały są punktowe i warunkowe względem checkpointu; nie obejmują całej zmienności treningu. Zmiana runtime blokuje wznowienie zamiast mieszać konteksty.

## Odbiór wyników

Po pobraniu ZIP można sprawdzić i rozpakować go do nowego katalogu, korzystając z istniejącej kontroli archiwów projektu. Podmień nazwę pobranego pliku w poleceniu:

```bash
uv run python -c 'from common.archives import extract_verified; extract_verified("/sciezka/transformer_ig_audit_outputs.zip", "transformer_ig_audit_output_manifest.json", "results/large/ig_audit_received")'
uv run python -m scripts.summarize_transformer_ig_audit --root results/large/ig_audit_received/full --output results/transformer_ig_convergence_summary.json
```

Odbiór wymaga tych samych lokalnych plików referencyjnych z przygotowania paczki. Podsumowanie kontroluje tożsamość, pełny protokół, rekordy i odtworzenie historycznych metryk. W razie różnic środowiska nie należy automatycznie aktualizować raportu. Po uzyskaniu kompletnych wyników trzeba ponownie ocenić ranking IG, kontrasty skali i wszystkie wnioski korzystające z historycznego IG: H1, H2, H4 oraz zgodność z e-SNLI. Osobno należy porównać liczbę i strukturę wykluczeń między skalami. Samo ukończenie notebooka nie oznacza akceptacji numerycznej wszystkich wejść.
