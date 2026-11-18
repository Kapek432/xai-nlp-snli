# Korekty metodologiczne i kontrola IG

W raporcie poprawiono opis addytywności atrybucji, pełnego rankingu LIME, heurystycznej redukcji signed_max i porównywania różnych skal wyjścia. Nowe wyniki obejmują kontrolę długości H4, audyt źródłowych zdań SST-2 oraz błędy zupełności historycznego IG na wszystkich 3000 przypadkach głównej próby. Historyczne checkpointy i publikacje pozostają punktem odniesienia. Pełne przeliczenie GPU odebrano 2026-11-18: zweryfikowano 6042 pliki i 6000 warunków z 12 checkpointów. Zaakceptowano 2365/3000 logitów i 2023/3000 prawdopodobieństw. Odtworzenie historycznych metryk jest dokładne. Porównanie skal obejmuje 1937 wspólnie zaakceptowanych przypadków; wykluczenia zmieniają strukturę długości i klas.

## Wykonane analizy

- `results/snli_h4_length_controls.json` i `results/cdsc_e_h4_length_controls.json`: 250 par na zbiór, checkpoint 42, 13 konfiguracji metod, wszystkie pary i osobne klasy. Częściowa korelacja Spearmana kontroluje rangi widocznych długości obu segmentów i klasę. Bootstrap ponownie dopasowuje kontrolę w każdym losowaniu. Zależność IG na SNLI osłabła do -0,052 z przedziałem obejmującym zero; w CDSC-E pozostaje ujemna (-0,220).
- `results/sst2_source_audit.json`: dopasowano 60 388/60 610 rekordów train, 6722/6739 val oraz 872/872 test. Wspólne źródłowe drzewa train/val są potwierdzone; wszystkie zdania lokalnego testu pochodzą z oryginalnego dev i nie występują jako poddrzewa oryginalnego train. Zmiana historycznych splitów wymagałaby nowych treningów. Źródła, sumy SHA-256 i wieloznaczność są zapisane w wynikach.
- `results/transformer_ig_historical_numerics.json`: błąd sumy wkładów dla IG-50 na 12 checkpointach, po 250 wejść. Mały błąd sumy nie potwierdza stabilności poszczególnych słów.

Przed uruchomieniem audytu SST-2 przywróć `data/raw/trees/{train,dev,test}.txt`. Skrypt audytu ich nie pobiera; brak plików daje status `source_unavailable`, który nie jest odtworzeniem ukończonej analizy. Poniższa komórka pobiera brakujące kopie z zapisanego mirroru i sprawdza odciski oryginalnego audytu przed wykonaniem polecenia. Wymaga dostępu do sieci tylko dla brakujących plików.

```python
import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

report = json.loads(Path("results/sst2_source_audit.json").read_text())
folder = Path("data/raw/trees")
folder.mkdir(parents=True, exist_ok=True)
for split in ("train", "dev", "test"):
    path = folder / f"{split}.txt"
    expected = next(info for name, info in report["input_fingerprints"].items()
                    if name.endswith(f"/data/raw/trees/{split}.txt")
                    or name == f"data/raw/trees/{split}.txt")
    if not path.is_file():
        urlretrieve(report["mirror_url_template"].format(split=split), path)
    data = path.read_bytes()
    if {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)} != expected:
        raise ValueError(f"Źródło SST różni się od ukończonego audytu: {path}")
```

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
uv run python -c 'from common.archives import extract_verified; extract_verified("/sciezka/transformer_ig_audit_outputs.zip", "transformer_ig_audit_output_manifest.json", "results/large/ig_audit_received/20261118")'
uv run python -m scripts.summarize_transformer_ig_audit --root results/large/ig_audit_received/20261118/full --output results/transformer_ig_convergence_summary.json
```

Odbiór wymaga tych samych lokalnych plików referencyjnych z przygotowania paczki. Podsumowanie kontroluje tożsamość, pełny protokół, rekordy i odtworzenie historycznych metryk. W razie różnic środowiska nie należy automatycznie aktualizować raportu. Odebrane wyniki wykorzystano do ponownej oceny rankingu i kontrastów skali oraz H4 (seed 42, logit). Osobno wykonano już powtórzenia H2 i e-SNLI na zaakceptowanym nowym IG; H1 również wykonano z notebooka 11 i odebrano 672 warunki siedmiu konfiguracji; po kontroli akceptacji pozostało 527. Raport zawiera kontrasty na wspólnych podzbiorach. Szczegóły opisuje instrukcja „H1 - kontrola zbieznosci i domkniecie H2 eSNLI.md”. Osobno należy porównać liczbę i strukturę wykluczeń między skalami. Samo ukończenie notebooka nie oznacza akceptacji numerycznej wszystkich wejść.

## Wyniki odebrane 2026-11-18

Dowód odbioru: `results/transformer_ig_audit_import_verification.json`. Odtworzone podsumowanie: `results/transformer_ig_convergence_summary.json`. Kontrola śladów i zestawień: `results/transformer_ig_audit_analysis.json`. Powtórzenie H4: `results/transformer_ig_audit_h4.json`. Szczegóły pozostają w `results/large/ig_audit_received/20261118`, a oryginalny ZIP jest zachowany w Downloads.

LIME prowadzi w comp. w 20/24 ustawień na zaakceptowanych podzbiorach logitu i 18/24 prawdopodobieństwa. Zliczenia są opisowe i różnią się sposobem zestawienia od historycznego 65/72. Na PolEmo2 akceptowane są częściej krótsze opinie; minimum to 53/250 przypadków dla prawdopodobieństwa seeda 44. Przedziały pozostają warunkowe i punktowe. Nowe wyniki nie uzasadniają rozszerzania wniosków na przypadki niespełniające kryteriów. Po kontroli długości i klasy nowe IG na wspólnych podzbiorach H4 zachowuje jakościowy wynik: przedział SNLI obejmuje zero, CDSC-E pozostaje ujemne; przedziały zmian względem starego IG obejmują zero.

```bash
uv run python -m scripts.summarize_transformer_ig_audit --root results/large/ig_audit_received/20261118/full --output results/transformer_ig_convergence_summary.json
uv run python -m scripts.analyze_received_ig_audit
uv run python -m scripts.analyze_ig_audit_h4
```
