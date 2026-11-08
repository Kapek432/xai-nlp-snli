# Etap 3 - porównanie metod BiLSTM B

Przygotowano i uruchomiono osobną kolejkę porównania metod na dokładnie tej samej diagnostycznej macierzy 90 wejść val SNLI/CDSC-E, checkpointów i targetów. Zapisane IG i ich metryki są importowane bez zmian; każda metoda referencyjna dostaje pełne 90 wejść, także dziewięć bez ilościowego wyniku IG. Kontrasty z IG powstają dopiero na sprawdzonym przecięciu dostępnych ID. To diagnostyka na celowej próbie val, bez deklaracji pełnej ewaluacji testowej lub zamknięcia P4/P5.

## Zamrożona macierz i ustawienia

Plan `results/bilstm_method_comparison_plan.json`, ID `643621469f477adb9105c7e5c22becf6cb04b2a309e30cb443552ce0c624bb15`, obejmuje 13 warunków na wejście:

- IG: jeden importowany warunek, 81 dostępnych wyników i dziewięć jawnych braków.
- Random: osobno seedy wyjaśnienia 101, 102 i 103.
- Occlusion: osobno wyjaśnienie przez delete i przez mask.
- Gradient × input: logit stałego targetu, suma po współrzędnych embeddingu.
- LIME: osobno seedy 101/102/103, 500 próbek, delete, kernel width 25, Ridge alpha 1.
- SHAP: osobno seedy 101/102/103, PermutationExplainer, 2049 ewaluacji, delete.

Łącznie plan zawiera 1170 rekordów metoda-wejście: 90 importów IG i 1080 nowych wyjaśnień. To jednostka zapisu tego runnera, odrębna od jobów wcześniejszego Colaba. Pozostają wszystkie pięć wariantów B i seedy treningu 42/43/44. Nie wybierano referencyjnych wejść według sukcesu IG. Kolejność wykonania preferuje szybkie metody, a wewnątrz warunku znaną długość wejścia i ID; nie zmienia pokrycia.

Budżet SHAP 2049 odpowiada istniejącemu protokołowi badawczemu w `eval/xai_plan.py`, a nie ogólnemu domyślnemu 200 z configu. Przekracza minimalne 2*n+1 także dla 110 widocznych słów najdłuższego wejścia. SHAP jest aproksymacją gry wystąpień z jednym zerowym tłem, a LIME lokalnym modelem prawdopodobieństwa; ich parametry i skala są zapisane w metadanych. Rollout pozostaje w zakresie Transformerów, ponieważ BiLSTM B nie ma takiej macierzy attention. Own/Captum jest wcześniejszą kontrolą implementacji IG i nie podwaja tego warunku porównania.

Metryki mają identyczne 1/5/10/20/50%, delete/mask, signed ranking, natywny znacznik `<unk>` i oryginalny stały target. Gry wyjaśniające LIME/SHAP używają delete; oba tryby metryk są liczone niezależnie od trybu wyjaśniania. Dodatkowe 0/100% kontrolują końce siatki. Wspólny kontekst opisuje checkpoint, wejście, klasę i widoczne pozycje; nie przypisuje metodom probabilistycznym baseline PAD lub skali logitu IG. Właściwe skale i parametry każdej metody pozostają w jej metadanych.

## Sparowane porównania

`eval/bilstm_method_comparison.py` sprawdza metryki i łączy rekordy wyłącznie po wspólnym ID, z tym samym run_id, wariantem, seedem treningu, hashem checkpointu, wejściem, targetem, segmentami i offsetami słów. Oryginalne prawdopodobieństwa muszą być zgodne w tolerancji 1e-6. Każdy kontrast ma osobny warunek metody i seed wyjaśnienia; nie uśredniamy replikacji losowych ani seedów treningu przed porównaniem.

Kontrast to średnia sparowanych różnic `IG minus reference`: dodatnia comp i ujemna suff sprzyjają IG dla tej metryki i perturbacji. Ujemne wartości metryk lub różnic pozostają ujemne. Raport podaje liczebności obu dostępnych prób, wspólne ID i wykluczone ID po każdej stronie. Pusta wspólna próba daje `None`, a nie zero. Osobnych średnich z różnych podprób nie należy odejmować zamiast użycia sparowanego kontrastu.

Podsumowania zachowują osobne warianty, seedy treningu, warunki metody, perturbacje i k, z mianownikiem sześciu zaplanowanych wejść na model. Przy kompletnym przebiegu jest 1950 takich warunków oraz 1800 kontrastów z IG, każdy z oboma wskaźnikami. Nie wyznaczamy przedziałów ufności, istotności ani rankingu populacyjnego na podstawie sześciu celowo dobranych wejść val. Pełna próbka testowa, pozostałe rodziny i szersze porównania pozostają w pierwotnym zakresie projektu.

## Trwały zapis i uruchamianie

`scripts/compare_bilstm_xai_methods.py` wiąże manifest z kodem, wersjami bibliotek, ustawieniami, dowodem odbioru słownych IG oraz wszystkimi źródłowymi rekordami. Przed użyciem checkpointu sprawdza jego hash. Ma blokadę jednego zapisującego procesu, atomowy zapis każdego rekordu i indeks SHA-256. Wznowienie sprawdza cały istniejący inwentarz przed aktualizacją indeksu, a następnie pomija zapisane rekordy. Błąd wyjaśnienia lub metryki zapisuje jako błąd wykonania i zatrzymuje kolejkę; nie zastępuje go sukcesem lub dawnym niepowodzeniem IG.

```bash
uv run --no-sync python scripts/compare_bilstm_xai_methods.py --prepare --run
# Wznowienie kolejnych metod bez ponownego liczenia zapisanych rekordów:
uv run --no-sync python scripts/compare_bilstm_xai_methods.py --run
# Kontrola/import bez nowych wyjaśnień, gdy kolejka nie jest aktywna:
uv run --no-sync python scripts/compare_bilstm_xai_methods.py --run --max-new-cases 0
```

`--max-new-cases` ogranicza nowe wyjaśnienia referencyjne w danym wywołaniu; importy IG nie zużywają tego limitu. Domyślny limit 1080 pozwala przejść całą pozostałą macierz. Nie ma checkpointów wewnątrz pojedynczego LIME/SHAP: przerwane, jeszcze niezapisane wyjaśnienie może wymagać ponownego wykonania. Budżety próbek/ewaluacji są stałe; nie jest to runner z twardym limitem czasu każdej metody. Nie przelicza IG ani treningów i działa lokalnie na CPU.

Pełne wyjaśnienia, diagnostyki dopasowania i rekordy metryk są w `results/large/bilstm_method_comparison/<plan_id>/`. `latest.json` jest bieżącym licznikiem i może być czytany podczas pracy. Dziennik pełnego uruchomienia to `continuation.log` w tym katalogu. `results/bilstm_method_comparison_analysis.json` jest snapshotem z ostatniego zakończonego wywołania runnera, a nie licznikiem na żywo; jego `complete` rozróżnia częściowy i pełny przebieg. Aktywnej kolejki nie należy dublować drugim procesem zapisującym.

## Pierwszy odbiór

Przed uruchomieniem całej kolejki sprawdzono 90 importów IG i sześć rzeczywistych przypadków random/101. Snapshot odbioru obejmuje 96/1170 rekordów, w tym 81 dostępnych IG, dziewięć braków IG i sześć referencji. Wznowienie z limitem zero zachowało identyczne pliki, indeks i analizę. Dowód: `results/bilstm_method_comparison_launch_verification.json`. Następnie uruchomiono pozostałe 1074 wyjaśnienia w tej samej kolejce. Ten snapshot nie jest wynikiem końcowym.

Regresja: 157 testów przechodzi, Ruff i kontrola białych znaków przechodzą. Testy obejmują wszystkie rodziny referencyjne na rzeczywistym małym B, polskie znaki i powtórzenia słów, stałą klasę, pełną macierz bez filtrowania referencji przez IG, odrzucenie różnych modeli/seedów/targetów/offsetów/prawdopodobieństw, rozłączne próby i zachowanie znaków różnic. Ukończenie tej diagnostycznej kolejki nie przyjmuje automatycznie protokołu IG B ani nie zamyka pełnej ewaluacji XAI.

## Końcowy odbiór i opisowa ilustracja

Kolejka zakończyła 1170/1170 rekordów: 1161 ma metryki, dziewięć pozostaje niedostępnych wyłącznie z powodu wcześniejszych niepowodzeń IG. Wszystkie 1080 nowych wyjaśnień referencyjnych są ukończone, bez błędów wykonania. Raport ma `complete=true`, 11 610 wierszy metryk, 1950 podsumowań warunków i 1800 sparowanych kontrastów, obejmujących 9720 wspólnych punktów wejście/warunek. Są to wiersze z oboma wskaźnikami, nie niezależne powtórzenia naukowe.

Audyt odtworzył wszystkie podsumowania i kontrasty z surowych rekordów, sprawdził 1170 plików i 15 checkpointów oraz zachowanie pełnych payloadów 90 importów IG. Wznowienie z limitem zero nie zmieniło żadnego pliku, indeksu lub analizy i nie uruchomiło nowego wyjaśnienia. Dowód końcowy: `results/bilstm_method_comparison_completion.json`.

Opisowa ilustracja obejmuje oba języki, wariant B/fastText, seed treningu 42, delete i k=20%, z osobną wspólną próbą sześciu wejść val na model. Poniżej różnice `IG minus reference` w kolejności Δcomp / Δsuff, w jednostkach prawdopodobieństwa:

- SNLI: względem random/101 wynoszą +0,354113 / -0,114006, a względem occlusion delete -0,131222 / +0,327777. IG ma korzystniejszy wynik obu metryk od randomu, a occlusion od IG, w tym konkretnym warunku.
- CDSC-E: względem random/101 wynoszą +0,336026 / -0,168908, a względem occlusion delete -0,127484 / -0,005282. W drugim porównaniu kierunek korzyści różni się między comp i suff.

To ilustracje na celowej próbie val; pełny raport zachowuje wszystkie warianty, seedy, perturbacje, k i referencje LIME/SHAP. Nie wyznaczają rankingu populacyjnego ani wyboru ustawień produkcyjnych. Wnioski dla próby testowej oraz figury i szerszy odbiór P4/P5 wymagają dalszej pracy.

Powtórzenie ścisłego audytu, bez generowania wyjaśnień:

```bash
uv run --no-sync python scripts/verify_bilstm_method_comparison.py --check-resume
```
