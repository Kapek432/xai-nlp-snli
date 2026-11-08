# Etap 3 - analiza walidacji IG BiLSTM

## Wynik i decyzja

Zakończono 540/540 przypadków CPU, bez błędów wykonania i timeoutów. Pełne zamrożone kryteria spełniło 339 przypadków (62.78%), a 201 nie. Zweryfikowano hashe wszystkich 540 indeksowanych plików, zgodność kohort i kodu z planem oraz ponownie obliczono każdy werdykt. Nie zmieniono kryteriów po obejrzeniu wyników.

Nie przyjmujemy jednego nowego protokołu IG dla wszystkich modeli. Wynik zbiorczy jest silnie zdominowany przez limit całkowania architektury B, a nie przez wykazany błąd predykcji. Następny pomiar powinien kalibrować koszt i dokładność na małej, ustalonej próbce B. Nie ma podstaw do powtarzania treningów lub całej macierzy 540 przypadków.

## PAD i UNK na tych samych przykładach

PAD spełnił kryteria w 164/270 przypadków (60.74%), UNK w 175/270 (64.81%). W 270 sparowanych jednostkach model/seed/przykład: oba przeszły w 163, tylko PAD w 1, tylko UNK w 12, żaden w 94. Sprawdzono zgodność stałej oryginalnej klasy celu wewnątrz każdej pary. To nie są dwie różne próbki tekstów.

Zysk UNK jest lokalny: dla PolEmo2 scratch wynik rośnie z 4/18 do 14/18; dla SNLI A/scratch z 16/18 do 18/18. Dla PolEmo2 fastText PAD ma 18/18, a UNK 17/18. Dla architektur B oba baseline mają 0/18 w każdym wariancie. Nie uzasadnia to automatycznej globalnej zamiany PAD na UNK. Baseline definiuje kontrast wyjaśnienia, a UNK nie oznacza neutralnego sentymentu.

Każdy poniższy mianownik 18 obejmuje 6 stałych wejść val × 3 seedy, łącznie z niepowodzeniami.

- `cdsc_e--bilstm--a--fasttext`: PAD 18/18, UNK 18/18.
- `cdsc_e--bilstm--a--scratch`: PAD 18/18, UNK 18/18.
- `cdsc_e--bilstm--b--fasttext`: PAD 0/18, UNK 0/18.
- `cdsc_e--bilstm--b--scratch`: PAD 0/18, UNK 0/18.
- `polemo2--bilstm--text--fasttext`: PAD 18/18, UNK 17/18.
- `polemo2--bilstm--text--scratch`: PAD 4/18, UNK 14/18.
- `snli--bilstm--a--fasttext`: PAD 18/18, UNK 18/18.
- `snli--bilstm--a--glove`: PAD 18/18, UNK 18/18.
- `snli--bilstm--a--scratch`: PAD 16/18, UNK 18/18.
- `snli--bilstm--b--fasttext`: PAD 0/18, UNK 0/18.
- `snli--bilstm--b--glove`: PAD 0/18, UNK 0/18.
- `snli--bilstm--b--scratch`: PAD 0/18, UNK 0/18.
- `sst2--bilstm--text--fasttext`: PAD 18/18, UNK 18/18.
- `sst2--bilstm--text--glove`: PAD 18/18, UNK 18/18.
- `sst2--bilstm--text--scratch`: PAD 18/18, UNK 18/18.

![Sukces numeryczny IG według wariantu i baseline](../results/figures/bilstm-ig-validation/numerical_success.png)

Wykres: [PNG](../results/figures/bilstm-ig-validation/numerical_success.png), [PDF](../results/figures/bilstm-ig-validation/numerical_success.pdf). Kolor oznacza odsetek spełniający wszystkie pierwotne kryteria, nie jakość merytoryczną wyjaśnień.

## Przyczyny niepowodzeń

Wszystkie 201 przypadków nie osiągnęły deklarowanej zbieżności przynajmniej jednego całkowania. W 196 był to jedyny niespełniony warunek. Dodatkowo 5 przypadków przekroczyło próg błędu zupełności i 5 próg stabilności atrybucji tokenów; w jednym z tych przypadków nie przeszła kontrola różnic skończonych. Powody nakładają się, więc nie wolno ich sumować do liczby przypadków. Nie stwierdzono przekroczenia progu zgodności oryginalnego logitu float32/64.

Pięć przypadków z dodatkowymi przekroczeniami dotyczy wyłącznie PolEmo2 scratch/PAD: seed 42 i najdłuższy tekst (708 tokenów), seed 43 i teksty długości 133, 168 oraz 708, seed 44 i tekst 708. Najdłuższe wejście jest obcinane do 256. Kontrola pochodnej nie przeszła dla seedu 42 i tekstu 708. Są to osobne sygnały niestabilności, nie tylko formalne nieosiągnięcie tolerancji estymatora.

Architektura B obejmuje 180 przypadków. Każdy z nich nie spełnił wyłącznie warunku zbieżności całkowania, a dokładniejszy wariant 1e-5 zawsze wyczerpał limit (2045 ocen, ponieważ siatka rośnie porcjami). Maksymalny bezwzględny błąd sumy wynosił około 0.000862 logitu, poniżej progu 0.01, a maksymalna różnica atrybucji tokenu między tolerancjami około 0.0000207, poniżej progu 0.001. Estymowany błąd L1 dokładniejszego całkowania pozostawał od około 0.0000196 do 0.0244, powyżej żądanej tolerancji 0.00001. Tych 180 wyników nie przeklasyfikowujemy jako sukcesy.

Mała różnica atrybucji pomiędzy dwoma ograniczonymi obliczeniami nie dowodzi dokładności: oba mogą zakończyć się na podobnej siatce z tym samym limitem, zanim osiągną tolerancję. B zawiera też operację abs(u-v), która może wprowadzać załamania pochodnej i utrudniać gładkie całkowanie Simpsona. To mechanizm do sprawdzenia, nie ustalona przyczyna całej obserwacji. Zwiększony budżet na małym pilocie pozwoli rozdzielić koszt estymatora od trwałej niestabilności.

W całych 1080 całkowaniach zapisano 694 zakończenia tolerancją, 368 wyczerpań budżetu i 18 wyczerpań precyzji maszynowej. To liczby całkowań, a nie przypadków.

## Koszt CPU

Suma zarejestrowanych czasów procesów wyniosła 9597.16 s, czyli około 2 h 40 min. Mediana pojedynczego przypadku wynosiła 9.60 s, empiryczny p95 87.85 s, maksimum 160.82 s, przy limicie 180 s. Czasy obejmują start workera i ładowanie modelu. Suma nie jest pomiarem ciągłego czasu całej kampanii: nie obejmuje przerw między uruchomieniami ani całego narzutu kontrolera. Użyto CPU, 4 wątków torch i 1 inter-op, torch 2.14.1; pełne środowisko jest w analizie JSON.

Dla PolEmo2 mediana PAD wyniosła około 21.60 s, a UNK 31.76 s; dla SNLI odpowiednio 15.17 i 12.17 s. Średnia sparowana różnica UNK minus PAD w całej macierzy to +1.78 s. Kolejność PAD/UNK była stała, a nie losowana, dlatego nie wnioskujemy o przyczynowej przewadze szybkości. W statystykach kosztu zachowano wszystkie przypadki, również nieprzechodzące kryteriów.

![Rozkład kosztu przypadków IG na CPU](../results/figures/bilstm-ig-validation/case_cost.png)

Wykres: [PNG](../results/figures/bilstm-ig-validation/case_cost.png), [PDF](../results/figures/bilstm-ig-validation/case_cost.pdf). Oś czasu jest logarytmiczna. Pudełka to kwartyle Q1-Q3, kreska to mediana, wąsy 1.5 IQR, punkty to obserwacje poza wąsami. Rozkład dotyczy tej macierzy wariantów i długości, nie średniego kosztu populacji tekstów i nie T4.

## Ograniczenia i następny krok

Sześć wejść na zbiór to celowo wybrane rangi długości, bez doboru po etykiecie lub wyniku. Nie są losową próbą populacyjną. Te same teksty wracają w różnych modelach i seedach, a przypadki nie są niezależnymi próbami statystycznymi. Nie wykonujemy testów istotności ani populacyjnych przedziałów ufności. Zbieżność numeryczna nie jest oceną wierności wyjaśnień. Poprzednich wyników testowych nie użyto do nowego doboru kohort ani do zamiany kryteriów.

Zalecany następny krok: odrębny, wersjonowany pilot budżetu B z niezmienionym PAD i kryteriami. Ustalić 4 przypadki przed pomiarem: CDSC-E B/fastText i SNLI B/GloVe, seed 42, najkrótszy i najdłuższy tekst z istniejących kohort val. Sprawdzić większy limit, np. 8192 ocen na całkowanie, pod zachowanym limitem czasu. To eksploracyjna kalibracja po analizie obecnych niepowodzeń, nie nowe niezależne potwierdzenie skuteczności. Nie uruchomiono jej w ramach tego raportu. Ewentualny sukces wymaga później kontroli pozostałych seedów i wariantów, a nie automatycznego przyjęcia progu.

Dla PolEmo2 scratch UNK pozostaje kandydatem do osobnego wariantu protokołu; jego 14/18 nie oznacza pełnej gotowości. Do czasu kalibracji przechowujemy oryginalne flagi niepowodzeń i nie publikujemy zbiorczych metryk XAI z pominięciem tych przypadków. Nie zmieniono produkcyjnego IG ani żadnych checkpointów. Wcześniejsze eksperymenty XAI Transformerów są odrębnym zakresem.

## Artefakty i odtworzenie

- [Pełna analiza i kompaktowe rekordy 540 przypadków](../results/bilstm_ig_validation_analysis.json).
- [Dowód weryfikacji analizy](../results/bilstm_ig_validation_analysis_verification.json).
- [Zamrożony plan](../results/bilstm_ig_validation_plan.json).
- [Skrypt analizy](../scripts/analyze_bilstm_ig_validation.py).

```bash
uv run --no-sync python scripts/analyze_bilstm_ig_validation.py
```

Skrypt wymaga kompletnego końcowego inwentarza, weryfikuje hashe wszystkich zapisanych przypadków i odtwarza werdykty z pierwotnych kryteriów. Odrzuca niekompletne lub powielone pary oraz różne klasy celu wewnątrz pary. Nie wykonuje ponownie IG. Kontrola kodu: 44 passed, Ruff i git diff --check. Oba wykresy PNG sprawdzono wizualnie.

## Wykonany pilot większego budżetu

[Raport pilota 8192 ocen](Etap3%20-%20pilot%20budzetu%20IG%20BiLSTM.md): dwa sukcesy CDSC-E, jedno wyczerpanie budżetu SNLI i jeden timeout SNLI. Pierwotne wyniki 540 przypadków zachowano. Nie zwiększamy limitu dla całej macierzy i nie przyjmujemy automatycznie jednego protokołu.
