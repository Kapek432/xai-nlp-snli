# Etap 3 - figury i wnioski BiLSTM B

Przygotowano 23 figury w PNG i wektorowym PDF, trzystronicowy PDF głównych figur oraz archiwum pełnego aneksu. Kanoniczne [notatki do omówienia i figury na spotkanie](../report/prezentacje/spotkanie3/bilstm_b_wyniki.md) znajdują się w docelowym katalogu materiałów. Nie wykonywano nowych wyjaśnień, predykcji lub treningów podczas rysowania.

## Wspólna próba i znaczenie osi

Najważniejsza kontrola dotyczy mianownika: średnie metod referencyjnych przeliczono na dokładnie tych ID, które przeszły kryteria IG w danym checkpointcie. Krzywe obejmują łącznie 81 dostępnych wejść, z osobnym n=3-6/6 dla każdego modelu/seedu. Referencje nadal mają pełne 90/90 w źródłowym eksperymencie, a dziewięć nieudanych IG nie znika z raportu pokrycia. Nie użyto niesparowanych średnich referencji na pełnych sześciu wejściach tam, gdzie IG ma tylko trzy lub pięć wyników.

Każda krzywa zachowuje wariant, seed treningu i seed metody. Główne figury pokazują fastText/42 i method101 jako ilustrację EN/PL; aneks zawiera pełną macierz. Oś wyniku to punkty procentowe, czyli 100 razy różnica prawdopodobieństwa, a nie surowe prawdopodobieństwo lub procent zmiany względnej. Comp jest korzystniejsza w górę, suff w dół. Zachowano ujemne wartości oraz rzeczywistą siatkę k=1/5/10/20/50%. Linie łączą obserwacje; przy krótkich tekstach zaokrąglenie liczby wybranych słów może dawać płaskie odcinki.

Figury paired pokazują wszystkie indywidualne różnice IG minus referencja przy ilustracyjnym k=20% oraz ich średnią. Pozioma wartość jest rzeczywistą różnicą; deterministyczne przesunięcie pionowe tylko rozsuwa kropki. To empiryczny rozrzut kilku wejść, bez CI populacyjnego i bez poolingu seedów. Dodatnia różnica comp i ujemna suff sprzyjają IG. Każda narysowana średnia różnicy jest sprawdzona względem wcześniej odebranego kontrastu z surowych rekordów.

## Pliki i odtwarzalność

- `eval/bilstm_figure_data.py` sprawdza manifesty źródłowe i 1170 rekordów oraz wyznacza wspólne kohorty i dane figur.
- `eval/bilstm_figure_plotting.py` rysuje trzy figury główne, 10 figur krzywych i 10 figur indywidualnych różnic ze średnimi.
- `scripts/plot_bilstm_method_comparison.py` wiąże źródła, kod, wersje i wybór ilustracji przez analysis_id, eksportuje PNG/PDF, tworzy ZIP i kopię głównych figur do prezentacji.
- `results/bilstm_method_figures_verification.json` wskazuje katalog figur, archiwum, dane wykresów, manifest prezentacyjny i hashe oraz wynik kontroli wizualnej.

```bash
uv run --no-sync python scripts/plot_bilstm_method_comparison.py
```

Bieżący analysis_id to `bilstm-methods-9554969945a38ad4`. Pełne dane i eksporty są w `results/figures/bilstm-methods-9554969945a38ad4/`; archiwum to `results/large/bilstm-methods-9554969945a38ad4_figures.zip`. Główne PNG/PDF, trzystronicowy pakiet i manifest skopiowano do `report/prezentacje/spotkanie3/figures/bilstm-methods-9554969945a38ad4/`. W tym module figur i notatek nie ma dat organizacyjnych.

`plot_data.json` zachowuje ID, wartości pojedynczych wejść, średnie 1950 komórek krzywych i 360 warunków ilustracyjnych różnic. `figure_index.json` wiąże komplet PNG/PDF i README. Archiwum jest sprawdzane po SHA-256 i dokładnym inwentarzu. Ponowny eksport w tym samym kontekście używa zweryfikowanych istniejących plików i zachowuje ich hashe; zmiana kodu lub źródeł daje nowy analysis_id. Istniejące zmienione bajty są błędem, a nie powodem cichego nadpisania.

## Odbiór i dalszy zakres

Przeszły 24 testy danych figur i porównań, Ruff oraz kontrola białych znaków. Testy wykrywają użycie pełnej próby referencji zamiast wspólnej, mieszanie seedów, zmianę ID lub targetu, brakujące warunki i niezgodny kontrast. Obejrzano trzy główne PNG, układy wszystkich 20 figur aneksu oraz szczegółowe przykłady obu typów figur. Trzy strony gotowego PDF wyrenderowano przez Poppler i sprawdzono wizualnie. Nie obcięto opisów, legend lub ujemnych wartości; wynik QA i liczba stron są w dowodzie odbioru.

Materiał nadaje się do omówienia tej diagnostycznej konfiguracji. Wnioski opisowe i dokładne przykłady liczbowe są w jednym pliku notatek do spotkania. Pełna prezentacja, badania testowe, CI dla właściwego planu badawczego, pozostałe modele i dalszy odbiór P4/P5 pozostają otwarte.
