# Spotkanie 3 - materiały

Prezentacja postępu badań: 41 slajdów w natywnym formacie LaTeX Beamer/PDF. Zachowuje motyw AGH, proporcje 16:9, autorów, stronę tytułową, nagłówki, stopki, bloki i tabele z `../spotkanie2/spotkanie2.tex`. Nie zmienia poprzedniej prezentacji ani wspólnego motywu. Nie zawiera dat kalendarzowych.

- `spotkanie3.pdf` - wersja do wyświetlenia.
- `spotkanie3.tex` - edytowalne źródło prezentacji.
- `Spotkanie3 - outline.md` - kolejność i główna myśl każdego slajdu.
- `Spotkanie3 - plan mówienia.md` - notatki do wszystkich 41 slajdów, interpretacje liczb i granice wniosków.
- `Spotkanie3 - źródła i mapa kodu.md` - powiązanie slajdów z wynikami i implementacją.
- `generated/` - wspólne tabele prezentacji i raportu, mapy atrybucji oraz manifest źródeł.
- `figures/slides/` - wykresy porównawcze do slajdów (PDF i PNG).

Opisy osi, objaśnienia tytułów i opisowe etykiety legend wykresów są po polsku, zgodnie z poprzednią prezentacją. Zachowano nazwy metod i standardowe terminy metryk; warianty okluzji mają osobne etykiety usuwania i maskowania.

## Na ilu przykładach oceniamy?

Slajd 5 dotyczy jakości predykcji: każdy model oceniamy na całym teście swojego zbioru (872/9824/722/1000). Slajd 6 dotyczy XAI: główne porównanie SST-2 obejmuje 250 tych samych tekstów dla wszystkich metod (metody szybsze mają dodatkowo pełne przebiegi na 872). Diagnostyka BiLSTM B korzysta z 12 różnych par walidacyjnych: 6 SNLI + 6 CDSC-E. Ich ocena przez różne warianty i seedy daje 90 przypadków model-wejście, z których 81 zaakceptowano dla IG. Wspólna próba porównania metod ma od 3 do 6 par na model; nie jest to test na 81 niezależnych tekstach.

## Skąd liczby treningów?

Slajd 8 rozpisuje 15 wariantów BiLSTM: SST-2 (1 kodowanie × 3 embeddingi = 3), SNLI (2 × 3 = 6), PolEmo2 (1 × 2 = 2), CDSC-E (2 × 2 = 4). Każdy wariant ma trzy treningi końcowe z seedami 42/43/44: 15 × 3 = 45. Slajd 9 pokazuje cztery niezależnie dostrajane konfiguracje Transformerów, po jednej na zbiór: 4 × 3 = 12. Slajd 10 oddziela te 57 modeli końcowych od 272 prób strojenia (240 BiLSTM i 32 Transformerów). Próby strojenia wynikają z siatek 2⁴ = 16 i 2³ = 8; szczegóły i wartości osi opisano również w notatkach. Epoki i zadania XAI nie są jednostką tych liczników.

## Wyjaśnienie i kontrola IG

Slajdy 17-20 tworzą osobną sekwencję: punkt odniesienia i intuicja IG, zupełność z objaśnieniem symboli oraz przykładem rachunkowym, zgodność własnego IG z Captum przy 256 punktach Gaussa, a następnie empiryczna kontrola zbieżności. Notatki wyjaśniają jednostki progów, sens punktów całkowania, różnicę między testami i ograniczenia interpretacji. Przykład logitów 2 i 5 jest wyłącznie ilustracją rachunkową. Kontrola Captum przy 256 punktach nie jest opisywana jako test całej drabiny do 4096.

## Status eksperymentów

Wszystkie 45 końcowych treningów BiLSTM i 12 Transformerów są zakończone. Pełna ocena XAI Transformerów jest dostępna dla SST-2 i PolEmo2. Wyniki PolEmo2 mają osobny dowód importu `results/polemo2_xai_import_verification.json` oraz analizę `results/polemo2_xai_analysis.json`. SNLI i CDSC-E nadal wymagają kompletnych wyników XAI, ich weryfikacji i importu. Materiały nie traktują częściowych backupów jako wyników końcowych i nie uruchamiają nowych eksperymentów.

BiLSTM B: 12 celowo dobranych par walidacyjnych ocenianych przez różne modele daje 90 przypadków model-wejście, z których 81 spełniło kryteria IG. Nie jest to reprezentatywny test jakości XAI. Slajdy 34-38 są ilustracją na jednym seedzie treningu i jawnie wskazanej próbie. SST-2: slajdy 24-25 korzystają z tych samych 250 wejść, a pasma są warunkowymi, punktowymi przedziałami bootstrap. Pozostałe seedy pozostają dostępne w pełnych źródłach.

## Miejsca na wyniki przed wystąpieniem

Slajdy 26-27 przedstawiają zweryfikowane wyniki PolEmo2/HerBERT na wspólnych 250 wejściach, dla treningu 42 i metod losowych 101. Pełna analiza zachowuje wszystkie 39 warunków i oddziela seedy. Slajdy 28-31 nadal zawierają po dwa placeholdery na SNLI/DistilBERT i CDSC-E/HerBERT: usuwanie oraz maskowanie słów. Slajdy 32-33 to wspólne porównanie wierności EN/PL i wrażliwość na perturbację. Każdy pozostały placeholder jest oznaczony na slajdzie, w outline i notatkach oraz komentarzem `% placeholder:` w źródle TeX. Slajd 4 opisuje docelowy zakres wystąpienia.

Po odbiorze danych: zweryfikować kompletność i pochodzenie wyników, zestawić metody na wspólnych wejściach, wstawić wykresy z polskimi opisami, podać próby i seedy, uzupełnić interpretacje oraz końcową syntezę na slajdzie 41. Dopiero wtedy usunąć widoczne oznaczenia placeholderów i notatkę roboczą na slajdzie 4. Aktualny raport oraz manifest źródeł zachowują rzeczywisty status eksperymentów; samo dodanie placeholderów go nie zmienia.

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

Generator sprawdza zgodność 45 końcowych wyników BiLSTM z podsumowaniem, metryk Transformerów z importowanymi historiami, fingerprintów źródeł SST-2 i BiLSTM B oraz surowych rekordów porównania metod. Wykresy PolEmo2 odtwarza osobne polecenie `.venv/bin/python scripts/analyze_polemo2_xai.py /sciezka/polemo2_xai_outputs.zip`. Nie wywołuje modeli ani nie wymaga GPU. Odebrane wielkie artefakty pozostają w ignorowanych katalogach `results/large/`, `results/experiments/` i `results/statistics/`; tabele, wykresy i PDF są dołączone do materiałów, więc samo wyświetlenie prezentacji ich nie wymaga.

## Transformer a najlepszy model bez Transformera

Slajd 15 porównuje średnie testowe macro-F1 Transformera i najwyższy raportowany wynik modelu bez Transformera w każdym zbiorze. Spośród 15 wariantów BiLSTM i zapisanych baseline’ów najwyższe wartości mają wskazane BiLSTM; dla słupków obu rodzin dostępne są trzy końcowe treningi. Kreski oznaczają SD, nie CI. „Najlepszy” to opisowy lider średniej na teście, nie nowa selekcja modelu; dobór hiperparametrów na walidacji pozostaje bez zmian. Dane i źródła: `generated/transformer_vs_best_nontransformer.json`. Wykres odtwarza `scripts/prepare_transformer_comparison_slide.py`, bez nowych treningów i inferencji.

## Opisy wykresów i wnioski

Slajdy 24-25 i 34-35 mają widoczne wnioski pod wykresem oraz podpisy określające próbę i ustawienia. Plan mówienia rozdziela czytanie osi, odczyt danych, wniosek i ograniczenia. Wnioski liczbowe odnoszą się do wspólnego progu 20%, treningu 42 i seeda metod losowych 101; nie są rankingiem całych populacji ani wyborem optymalnego progu na teście. SST-2 zachowuje warunkowe przedziały po 250 tekstach, a BiLSTM B opis małej próby sześciu par. Liczby i fingerprinty źródeł: `generated/plot_commentary.json`. Placeholdery nie otrzymały fikcyjnych wyników; rozszerzono instrukcje ich przyszłego opisu.

## Aktualizacja aplikacji

Slajd 39 pokazuje nowe funkcje względem spotkania 2: 12 własnych Transformerów EN/PL, siedem metod XAI, porównanie heatmap i comp./suff. pojedynczego przykładu. Pełne dashboardy wierności, artefaktów, e-SNLI i ablacji pozostają zablokowane; również warianty B i pretrained BiLSTM nie zostały przedstawione jako dostępne w interfejsie. Bieżący rejestr i flagi sprawdzono przez HTTP TestClient bez wczytywania modeli do nowej inferencji. Hashe implementacji porównania odpowiadają wcześniej zweryfikowanej integracji z rzeczywistymi modelami. Źródła i bieżący stan: `generated/application_status.json`.

## Raport i weryfikacja

Raport zachowuje stare baseline’y jako osobny etap i dodaje wyniki trzech seedów, diagnostykę IG, SST-2 oraz małe porównanie BiLSTM B. Główne zmiany: `report/sections/metodologia.tex`, `wyniki.tex`, `dyskusja.tex`, `wnioski.tex`; spójność opisu poprawiono też w `cel_zakres.tex` i `stan_wiedzy.tex`. Tabele i wykresy mają jedno wspólne źródło z prezentacją.

Dowód sprawdzenia materiałów: `results/meeting3_materials_verification.json`. Obejmuje źródła liczb, liczbę slajdów, zgodność outline’u i notatek, kompilację oraz przegląd wizualny. Nie jest dowodem zakończenia brakujących eksperymentów.
