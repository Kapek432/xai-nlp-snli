# Etap 3 - analiza pełnej walidacji Gaussa dla B

## Wynik i decyzja

Zakończono i zweryfikowano 90/90 przypadków: 48 spełniło zamrożone kryteria Gaussa 256/1024, 42 nie. Wszystkie procesy zakończyły się poprawnie, bez timeoutów. Cztery wyniki przejęto ze zweryfikowanego pilota, a 86 zmierzono od nowa. Nie uruchamiano dodatkowych pomiarów ani treningów podczas tej analizy.

Decyzja: stała konfiguracja Gaussa 256/1024 nie zostaje globalnym protokołem ilościowego IG dla B. Wynik pilota 4/4 nie uogólnił się na wszystkie seedy i długości. Zachowujemy oryginalne progi i nie przepisujemy niepowodzeń jako sukcesów. Nie zmieniono produkcyjnych domyślnych ustawień. Decyzja jest zapisana osobno w [pliku protokołu](../results/bilstm_ig_gauss_B_protocol_decision.json).

Wymaganie P4 dotyczące kwalifikacji IG dla nowych wariantów pozostaje otwarte. Nie redukujemy pełnej macierzy ani zakresu zadeklarowanych metod. Obecne wyniki można wykorzystywać jako diagnostykę z jawnie raportowanym pokryciem i ograniczeniami. Do bezwarunkowej oceny ilościowej B potrzebna jest odrębnie zdefiniowana i zwalidowana procedura doprecyzowania; nie uruchamiano jej automatycznie.

## Pokrycie i zmienność seedów

Każdy wariant ma sześć stałych wejść val i seedy 42/43/44, razem 18 przypadków. Liczniki obejmują także niepowodzenia.

- `cdsc_e--bilstm--b--fasttext`: 11/18; seedy 42: 4/6, 43: 5/6, 44: 2/6.
- `cdsc_e--bilstm--b--scratch`: 7/18; seedy 42: 6/6, 43: 1/6, 44: 0/6.
- `snli--bilstm--b--fasttext`: 16/18; seedy 42: 4/6, 43: 6/6, 44: 6/6.
- `snli--bilstm--b--glove`: 13/18; seedy 42: 4/6, 43: 4/6, 44: 5/6.
- `snli--bilstm--b--scratch`: 1/18; seedy 42: 0/6, 43: 0/6, 44: 1/6.

![Pokrycie numeryczne IG według wariantu i seedu](../results/figures/bilstm-ig-gauss-B/coverage_by_seed.png)

Wykres: [PNG](../results/figures/bilstm-ig-gauss-B/coverage_by_seed.png), [PDF](../results/figures/bilstm-ig-gauss-B/coverage_by_seed.pdf). Kolor oznacza część wejść spełniających wszystkie kryteria numeryczne, nie accuracy klasyfikatora ani jakość semantyczną wyjaśnienia.

SNLI B/fastText ma najwyższe pokrycie 16/18, a SNLI B/scratch najniższe 1/18. Dla CDSC-E B/scratch seed 42 daje 6/6, seed 43 tylko 1/6, a seed 44 0/6. Nie wybieramy korzystnego seedu po wyniku. Warianty mają osobno strojone konfiguracje i inne wagi; nie przypisujemy różnic samemu źródłu embeddingów.

## Dlaczego przypadki nie przeszły

Wszystkie 42 niepowodzenia obejmują różnicę atrybucji tokenu między 256 i 1024 większą niż 0.001. Mediana tej różnicy w nieprzechodzących przypadkach wynosi około 0.00212, a maksimum około 0.20945. Nie jest to wyłącznie jedna minimalna różnica na granicy progu.

Siedem przypadków dodatkowo przekroczyło próg zupełności 0.01 logitu przy 256 punktach. Dwa z nich przekroczyły go także przy 1024 punktach. Pozostałych pięciu nie przeklasyfikowujemy jako sukcesy tylko dlatego, że dokładniejszy poziom ma mały błąd sumy. Obowiązują obie ustalone kontrole i stabilność wartości tokenów. Powody niepowodzeń nakładają się.

Dwa niepowodzenia zupełności przy 1024 to SNLI B/scratch: seed 43, druga wybrana długość (18 tokenów), oraz seed 44, najdłuższy przykład (111 tokenów). Problemy występują więc także przy krótszych wejściach. Maksymalny bezwzględny błąd sumy w całej macierzy wyniósł około 0.966 przy 256 i 0.0305 przy 1024.

Własna reguła i Captum są zgodne przy 256 punktach dla wszystkich 90 przypadków; maksymalna różnica surowej atrybucji to około 3.98e-9. Różnice skończone i zgodność oryginalnego logitu float32/64 również przeszły. Zgodność implementacji przy tej samej liczbie punktów nie oznacza dostatecznej dokładności całki. Nie wykonywano oddzielnego Captum przy 1024 ani nie uzyskano zbieżnego odniesienia Simpsona dla każdego nowego przypadku.

## Dodatkowa analiza pozycji tokenów

Post-hoc sprawdzono pięć największych bezwzględnych atrybucji, w surowych pozycjach tokenów, przed agregacją słów i normalizacją heatmapy. Pozycje zerowe w obu regułach wykluczono przy progu 1e-12, remisy rozstrzygano indeksem pozycji. W tej macierzy każdy przypadek miał co najmniej pięć niezerowych pozycji. To nowa diagnostyka opisowa, nie kryterium odbioru i nie podstawa zmiany werdyktów.

Zbiór top5 był identyczny w 89/90 przypadków, a jego kolejność w 86/90. We wspólnych pozycjach top5 nie stwierdzono zmiany znaku. Jedna zmiana zbioru dotyczy CDSC-E B/scratch, seed 44, najdłuższego wejścia: cztery z pięciu pozycji pozostały wspólne. Wśród 42 niepowodzeń 41 miało ten sam zbiór top5.

To pokazuje różnicę między stabilnym wskazaniem ważnych pozycji a stabilnymi wartościami atrybucji. Nie jest to dowód zgodności z ludzkim uzasadnieniem, poprawności rankingu słów po innej agregacji ani odpowiedniej dokładności do comp/suff. Nie znosi przekroczeń błędu zupełności i nie zatwierdza progu stabilności dobranego po wyniku.

## Koszt i integralność

Nowe 86 workerów zużyło łącznie 2051.08 s, około 34 min 11 s; mediana wyniosła 18.18 s, empiryczny p95 78.40 s, maksimum 83.58 s. Czasy obejmują start procesu i model; nie obejmują całego narzutu kontrolera, przygotowania ani przerw użytkownika. Historyczny czas czterech importowanych przypadków wynosi osobno 140.43 s i nie jest nowym kosztem tej kolejki. Wyniku nie ekstrapolujemy na GPU lub populację tekstów.

Sprawdzono komplet 90 plików i ich hashe, pochodzenie czterech importów, kontekst planu, dane, środowisko oraz powiązania z checkpointami. Workery sprawdzały hashe wag przed pomiarami; analiza korzysta z zapisanych wyników i ich kontekstu. Ponownie obliczono sumy tokenów, błędy zupełności, różnice między poziomami i werdykty. Granica absolutna zapisanych różnic own/Captum wystarcza do potwierdzenia wymaganej tolerancji na wszystkich 90 wynikach. Ponownie zweryfikowano wszystkie 540 historycznych przypadków: ich 339 sukcesów i 201 niepowodzeń pozostało bez zmian.

## Konsekwencje dla planu i materiałów

Do materiałów na spotkanie można włączyć pełne porównanie klasyfikacji, niniejszy wykres seedów i wniosek RQ2: zgodność forwardów oraz dwóch implementacji IG trzeba oddzielać od dokładności całkowania i pokrycia metody. Ukończone treningi nie wymagają powtórzenia z powodu tej walidacji. Nie zmniejszamy planowanych liczebności próbek XAI i nie zamykamy P4 jako gotowego dla wszystkich modeli.

Przy dalszych metrykach XAI nieprzechodzące przypadki muszą pozostać oznaczone jako niedostępne z przyczyną. Ewentualna średnia po udanych wyjaśnieniach musi mieć jawny warunek i liczebność oraz osobne pokrycie pełnego planu. Nie zastępujemy brakujących metryk zerami i nie pomijamy ich bez opisu. Wariant do aplikacji wymaga bieżącej kontroli dla konkretnego wejścia; pokrycie 16/18 nie jest gwarancją dla dowolnego tekstu.

Następna praca nad IG, jeśli ma kwalifikować cały B, powinna z góry ustalić procedurę zwiększania dokładności tylko dla nieprzechodzących wejść, ograniczenie czasu i sposób raportowania niepowodzenia. Sama diagnoza nie uzasadnia kolejnego masowego podnoszenia wszystkich limitów. Taka zmiana jest nową wersją protokołu i wymaga kontroli na val. Obecna analiza nie uruchamia nowej serii i nie zatwierdza jej parametrów.

## Odtworzenie

- [Pełna analiza 90 przypadków](../results/bilstm_ig_gauss_B_validation_analysis.json).
- [Decyzja o protokole](../results/bilstm_ig_gauss_B_protocol_decision.json).
- [Dowód weryfikacji](../results/bilstm_ig_gauss_B_analysis_verification.json).
- [Skrypt analizy](../scripts/analyze_bilstm_ig_gauss_validation.py).

```bash
uv run --no-sync python scripts/analyze_bilstm_ig_gauss_validation.py
```

Skrypt odczytuje zapisane wyniki, weryfikuje końcowy inwentarz i nie wykonuje nowych predykcji ani IG. Kontrole: 61 passed, Ruff i git diff --check. Testy dodatkowe sprawdzają, że stały top5 nie ukrywa zmiany znaku lub niepowodzenia pierwotnych kryteriów, że zmiana granicy top5 jest wykrywana i że zapisana stabilność odpowiada wektorom. Wykres PNG sprawdzono wizualnie.
