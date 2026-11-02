# Spotkanie 3 - materiały

Prezentacja postępu badań: 35 slajdów w natywnym formacie LaTeX Beamer/PDF. Zachowuje motyw AGH, proporcje 16:9, autorów, stronę tytułową, nagłówki, stopki, bloki i tabele z `../spotkanie2/spotkanie2.tex`. Nie zmienia poprzedniej prezentacji ani wspólnego motywu. Nie zawiera dat kalendarzowych.

- `spotkanie3.pdf` - wersja do wyświetlenia.
- `spotkanie3.tex` - edytowalne źródło prezentacji.
- `Spotkanie3 - outline.md` - kolejność i główna myśl każdego slajdu.
- `Spotkanie3 - plan mówienia.md` - notatki do wszystkich 35 slajdów, interpretacje liczb i granice wniosków.
- `Spotkanie3 - źródła i mapa kodu.md` - powiązanie slajdów z wynikami i implementacją.
- `generated/` - wspólne tabele prezentacji i raportu, mapy atrybucji oraz manifest źródeł.
- `figures/slides/` - cztery szerokie wykresy do slajdów (PDF i PNG).

Opisy osi, objaśnienia tytułów i opisowe etykiety legend wykresów są po polsku, zgodnie z poprzednią prezentacją. Zachowano nazwy metod i standardowe terminy metryk; warianty okluzji mają osobne etykiety usuwania i maskowania.

## Skąd liczby treningów?

Slajd 7 rozpisuje 15 wariantów BiLSTM: SST-2 (1 kodowanie × 3 embeddingi = 3), SNLI (2 × 3 = 6), PolEmo2 (1 × 2 = 2), CDSC-E (2 × 2 = 4). Każdy wariant ma trzy treningi końcowe z seedami 42/43/44: 15 × 3 = 45. Slajd 8 pokazuje cztery niezależnie dostrajane konfiguracje Transformerów, po jednej na zbiór: 4 × 3 = 12. Slajd 9 oddziela te 57 modeli końcowych od 272 prób strojenia (240 BiLSTM i 32 Transformerów). Próby strojenia wynikają z siatek 2⁴ = 16 i 2³ = 8; szczegóły i wartości osi opisano również w notatkach. Epoki i zadania XAI nie są jednostką tych liczników.

## Status eksperymentów

Wszystkie 45 końcowych treningów BiLSTM i 12 Transformerów są zakończone. Pełna ocena XAI Transformerów jest dostępna dla SST-2. PolEmo2, SNLI i CDSC-E nadal wymagają kompletnych wyników XAI, ich weryfikacji i importu. Materiały nie traktują częściowych backupów jako wyników końcowych i nie uruchamiają nowych eksperymentów.

BiLSTM B: diagnostyka obejmuje 90 celowo dobranych przypadków walidacyjnych, z których 81 spełniło kryteria IG. Nie jest to reprezentatywny test jakości XAI. Slajdy 29-33 są ilustracją na jednym seedzie treningu i jawnie wskazanej próbie. SST-2: slajdy 19-20 korzystają z tych samych 250 wejść, a pasma są warunkowymi, punktowymi przedziałami bootstrap. Pozostałe seedy pozostają dostępne w pełnych źródłach.

## Miejsca na wyniki przed wystąpieniem

Slajdy 21-26 zawierają po dwa placeholdery na PolEmo2/HerBERT, SNLI/DistilBERT i CDSC-E/HerBERT: usuwanie oraz maskowanie słów. Slajdy 27-28 to wspólne porównanie wierności EN/PL i wrażliwość na perturbację. Każdy placeholder jest oznaczony na slajdzie, w outline i notatkach oraz komentarzem `% placeholder:` w źródle TeX. Nie zawiera fikcyjnych liczb ani wykresów. Slajd 4 opisuje docelowy zakres wystąpienia, a końcowe dalsze prace dotyczą analizy badawczej zamiast odbioru archiwów.

Po odbiorze danych: zweryfikować kompletność i pochodzenie wyników, zestawić metody na wspólnych wejściach, wstawić wykresy z polskimi opisami, podać próby i seedy, uzupełnić interpretacje oraz końcową syntezę na slajdzie 35. Dopiero wtedy usunąć widoczne oznaczenia placeholderów i notatkę roboczą na slajdzie 4. Aktualny raport oraz manifest źródeł zachowują rzeczywisty status eksperymentów; samo dodanie placeholderów go nie zmienia.

## Odtworzenie

Z katalogu głównego repozytorium, przy dostępnych odebranych wynikach i środowisku projektu:

```bash
UV_CACHE_DIR=/private/tmp/xai-plan-uv-cache XDG_CACHE_HOME=/private/tmp/xai-cache MPLCONFIGDIR=/private/tmp/xai-matplotlib uv run --no-sync python scripts/prepare_meeting3_materials.py
```

Następnie z tego katalogu:

```bash
tectonic --keep-logs spotkanie3.tex
```

Raport kompilujemy osobno, z katalogu `report`:

```bash
tectonic --keep-logs main.tex
```

Generator sprawdza zgodność 45 końcowych wyników BiLSTM z podsumowaniem, metryk Transformerów z importowanymi historiami, fingerprintów źródeł SST-2 i BiLSTM B oraz surowych rekordów porównania metod. Nie wywołuje modeli ani nie wymaga GPU. Odebrane wielkie artefakty pozostają w ignorowanych katalogach `results/large/`, `results/experiments/` i `results/statistics/`; tabele, wykresy i PDF są dołączone do materiałów, więc samo wyświetlenie prezentacji ich nie wymaga.

## Raport i weryfikacja

Raport zachowuje stare baseline’y jako osobny etap i dodaje wyniki trzech seedów, diagnostykę IG, SST-2 oraz małe porównanie BiLSTM B. Główne zmiany: `report/sections/metodologia.tex`, `wyniki.tex`, `dyskusja.tex`, `wnioski.tex`; spójność opisu poprawiono też w `cel_zakres.tex` i `stan_wiedzy.tex`. Tabele i wykresy mają jedno wspólne źródło z prezentacją.

Dowód sprawdzenia materiałów: `results/meeting3_materials_verification.json`. Obejmuje źródła liczb, liczbę slajdów, zgodność outline’u i notatek, kompilację oraz przegląd wizualny. Nie jest dowodem zakończenia brakujących eksperymentów.
