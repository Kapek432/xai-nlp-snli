# Spotkanie 3 - materiały

Prezentacja postępu badań: 46 slajdów w natywnym formacie LaTeX Beamer/PDF. Zachowuje motyw AGH, proporcje 16:9, autorów, stronę tytułową, nagłówki, stopki, bloki i tabele z `../spotkanie2/spotkanie2.tex`. Nie zmienia poprzedniej prezentacji ani wspólnego motywu. Nie zawiera dat kalendarzowych.

- `spotkanie3.pdf` - wersja do wyświetlenia.
- `spotkanie3.tex` - edytowalne źródło prezentacji.
- `Spotkanie3 - outline.md` - kolejność i główna myśl każdego slajdu.
- `Spotkanie3 - plan mówienia.md` - notatki do wszystkich 46 slajdów, interpretacje liczb i granice wniosków.
- `Spotkanie3 - źródła i mapa kodu.md` - powiązanie slajdów z wynikami i implementacją.
- `generated/` - wspólne tabele prezentacji i raportu, mapy atrybucji oraz manifest źródeł.
- `figures/slides/` - wykresy porównawcze do slajdów (PDF i PNG).

Opisy osi, objaśnienia tytułów i opisowe etykiety legend wykresów są po polsku, zgodnie z poprzednią prezentacją. Zachowano nazwy metod i standardowe terminy metryk; warianty okluzji mają osobne etykiety usuwania i maskowania.

## Na ilu przykładach oceniamy?

Slajd 5 dotyczy jakości predykcji: każdy model oceniamy na całym teście swojego zbioru (872/9824/722/1000). Slajd 6 dotyczy XAI: główne porównanie SST-2 obejmuje 250 tych samych tekstów dla wszystkich metod (metody szybsze mają dodatkowo pełne przebiegi na 872). Diagnostyka BiLSTM B korzysta z 12 różnych par walidacyjnych: 6 SNLI + 6 CDSC-E. Ich ocena przez różne warianty i seedy daje 90 przypadków model-wejście, z których 81 zaakceptowano dla IG. Wspólna próba porównania metod ma od 3 do 6 par na model; nie jest to test na 81 niezależnych tekstach.

## Skąd liczby treningów?

Slajd 10 rozpisuje 15 wariantów BiLSTM: SST-2 (1 kodowanie × 3 embeddingi = 3), SNLI (2 × 3 = 6), PolEmo2 (1 × 2 = 2), CDSC-E (2 × 2 = 4). Każdy wariant ma trzy treningi końcowe z seedami 42/43/44: 15 × 3 = 45. Slajd 11 pokazuje cztery niezależnie dostrajane konfiguracje Transformerów, po jednej na zbiór: 4 × 3 = 12. Slajd 12 oddziela te 57 modeli końcowych od 272 prób strojenia (240 BiLSTM i 32 Transformerów). Próby strojenia wynikają z siatek 2⁴ = 16 i 2³ = 8; szczegóły i wartości osi opisano również w notatkach. Epoki i zadania XAI nie są jednostką tych liczników.

## Wyjaśnienie i kontrola IG

Slajdy 19-22 tworzą osobną sekwencję: punkt odniesienia i intuicja IG, zupełność z objaśnieniem symboli oraz przykładem rachunkowym, zgodność własnego IG z Captum przy 256 punktach Gaussa, a następnie empiryczna kontrola zbieżności. Notatki wyjaśniają jednostki progów, sens punktów całkowania, różnicę między testami i ograniczenia interpretacji. Przykład logitów 2 i 5 jest wyłącznie ilustracją rachunkową. Kontrola Captum przy 256 punktach nie jest opisywana jako test całej drabiny do 4096.

## Status eksperymentów

Pełna ocena XAI Transformerów jest dostępna dla SST-2, PolEmo2, SNLI i CDSC-E. Dowody importu oraz analizy są w `results/`.

BiLSTM B: 12 celowo dobranych par walidacyjnych ocenianych przez różne modele daje 90 przypadków model-wejście, z których 81 spełniło kryteria IG. Nie jest to reprezentatywny test jakości XAI. Slajdy 36-40 są ilustracją na jednym seedzie treningu i jawnie wskazanej próbie. SST-2: slajdy 26-27 korzystają z tych samych 250 wejść, a pasma są warunkowymi, punktowymi przedziałami bootstrap. Pozostałe seedy pozostają dostępne w pełnych źródłach.

## Wyniki Transformerów i synteza

Slajdy 26-33 pokazują wyniki Transformerów. Slajdy 34-35 zestawiają liderów metryk przy usuwaniu oraz zmianę średnich LIME po maskowaniu. Pokazane ustawienie to 250 wspólnych wejść na zbiór, trening 42, seed metod losowych 101 i próg 20% dla tabel.

Slajdy 41 i 43 podsumowują metody XAI po pokazaniu wyników i map atrybucji. Slajd 41 liczy wyniki lepsze od rankingu losowego oraz pierwsze miejsca w ośmiu ustawieniach testowych Transformerów. Slajd 43 pokazuje liderów na czterech ustawieniach diagnostycznych BiLSTM B/fastText, po sześć par walidacyjnych na zbiór. W obu tabelach próg to 20%, trening 42 i seed metod losowych 101.

Slajd 42 zestawia średni czas jednego wyjaśnienia dla siedmiu metod na podstawie `results/cost_pilot_summary.json`. Czasy dotyczą pilotażu CPU na po 10 wejściach walidacyjnych i nie obejmują liczenia comp./suff.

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

Generator sprawdza zgodność 45 końcowych wyników BiLSTM z podsumowaniem, metryk Transformerów z importowanymi historiami, fingerprintów źródeł SST-2 i BiLSTM B oraz surowych rekordów porównania metod. Wykresy SNLI odtwarza `.venv/bin/python scripts/analyze_polemo2_xai.py /sciezka/snli_xai_outputs.zip --dataset snli`. To polecenie korzysta z gotowych wyników i działa na CPU. Duże artefakty pozostają w ignorowanych katalogach `results/large/`, `results/experiments/` i `results/statistics/`.

## Transformer a najlepszy model bez Transformera

Slajd 17 porównuje średnie testowe macro-F1 Transformera i najwyższy raportowany wynik modelu bez Transformera w każdym zbiorze. Spośród 15 wariantów BiLSTM i zapisanych baseline’ów najwyższe wartości mają wskazane BiLSTM; dla słupków obu rodzin dostępne są trzy końcowe treningi. Kreski oznaczają SD, nie CI. „Najlepszy” to opisowy lider średniej na teście, nie nowa selekcja modelu; dobór hiperparametrów na walidacji pozostaje bez zmian. Dane i źródła: `generated/transformer_vs_best_nontransformer.json`. Wykres odtwarza `scripts/prepare_transformer_comparison_slide.py`, bez nowych treningów i inferencji.

## Opisy wykresów i wnioski

Slajdy 26-27 i 33-34 mają widoczne wnioski pod wykresem oraz podpisy określające próbę i ustawienia. Plan mówienia rozdziela czytanie osi, odczyt danych, wniosek i ograniczenia. Wnioski liczbowe odnoszą się do wspólnego progu 20%, treningu 42 i seeda metod losowych 101; nie są rankingiem całych populacji ani wyborem optymalnego progu na teście. SST-2 zachowuje warunkowe przedziały po 250 tekstach, a BiLSTM B opis małej próby sześciu par. Liczby i fingerprinty źródeł: `generated/plot_commentary.json`.

## Aktualizacja aplikacji

Slajd 44 pokazuje 12 Transformerów EN/PL, BiLSTM A i B dla SNLI i CDSC-E (fastText, seed 42), porównanie metod oraz comp./suff. pojedynczego przykładu przez usuwanie lub maskowanie słów. Zakładka „Wierność” pokazuje zapisane krzywe testowe Transformerów na czterech zbiorach. „Wyniki modeli” obejmują 57 treningów końcowych i nowe wykresy. Stan rejestru aplikacji zapisano w `generated/application_status.json`.

## Raport i weryfikacja

Raport zachowuje stare baseline’y jako osobny etap i dodaje wyniki trzech seedów, diagnostykę IG, SST-2 oraz małe porównanie BiLSTM B. Główne zmiany: `report/sections/metodologia.tex`, `wyniki.tex`, `dyskusja.tex`, `wnioski.tex`; spójność opisu poprawiono też w `cel_zakres.tex` i `stan_wiedzy.tex`. Tabele i wykresy mają jedno wspólne źródło z prezentacją.

Dowód sprawdzenia materiałów: `results/meeting3_materials_verification.json`. Obejmuje źródła liczb, liczbę slajdów, zgodność outline’u i notatek, kompilację oraz przegląd wizualny. Nie jest dowodem zakończenia brakujących eksperymentów.

## Granice kontroli numerycznej i interpretacji

Kontrole na slajdach 21-23 dotyczą wyłącznie BiLSTM B. Krzywe i zestawienia Transformerów zachowują oryginalne wyniki IG z 50 krokami, bez kontroli zbieżności na ocenianych wejściach; pozycja IG w rankingu jest wstępna. Nie zmieniono wartości eksperymentalnych ani wspólnych prób 250 wejść.

Doprecyzowano ograniczenie podziału SST-2 względem fraz źródłowych zdań oraz fakt, że porównanie BiLSTM A/B nie izoluje samego sposobu kodowania. Raport opisuje LIME bez selekcji cech i odróżnia zupełność IG od liniowości wyjaśnianej funkcji.

## Cel diagnostyki IG i dobór sześciu par

Slajdy 7-8 wyjaśniają cel kontroli obliczeń IG oraz dobór sześciu par walidacyjnych według rang długości, bez selekcji po klasie lub wyniku. Liczba sześć jest wyborem budżetu diagnostycznego, nie gwarancją reprezentatywności. Notatki rozdzielają 12 różnych par, 90 ocen model-wejście i 81 zaakceptowanych obliczeń.

Slajd 7 uzasadnia osobną diagnostykę wariantu B przed oceną wierności. Slajd 24 rozdziela możliwe trudności całkowania, załamania pochodnej w abs(u-v) i przekroczenie czasu; nie przypisuje niepotwierdzonej przyczyny poszczególnym przypadkom.
