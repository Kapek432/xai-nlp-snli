# Etap 3 - bootstrap i sparowane porównania

`eval/bootstrap.py` implementuje percentylowe przedziały średniej i sparowanej różnicy średnich. `eval/published_jobs.py` weryfikuje ukończone publikacje runnera, a `eval/explanation_statistics.py` i CLI `scripts/analyze_explanations.py` tworzą odtwarzalny raport z zapisanych rekordów. Modele, checkpointy i oryginalne dane nie są otwierane; wyjaśnienia i comp/suff nie są ponownie generowane.

## Co estymujemy

Jednostką resamplingu jest przykład o unikalnym `example_id`. Każdy job dostaje osobne CI dla każdego k, strategii i metryki. Przedziały są warunkowe względem ustalonego checkpointu i seedu wyjaśnienia. Seedy treningu 42/43/44 i seedy metod 101/102/103 pozostają osobnymi jobami. Trzy wykonania na 1000 wspólnych ID nie tworzą próby 3000 niezależnych przykładów.

Bootstrap losuje z powtórzeniami n przykładów z n obserwowanych ID, oblicza średnią dla każdego resampla i wybiera dolny/górny percentyl. Domyślne ustawienia z konfiguracji to 1000 resampli i nominalny poziom 0.95. Wykorzystujemy lokalny PCG64; seed bootstrapu jest zapisywany oddzielnie rolą od seedów treningu i metody. Generowanie indeksów w blokach ogranicza pamięć i nie zmienia strumienia losowego.

Przedziały opisują zmienność przykładów w empirycznej próbie przy założeniu niezależnych jednostek. Same unikalne ID nie dowodzą niezależności: powtórzenia, wspólne przesłanki lub inne grupy źródłowe mogą naruszać to założenie. Obecny wariant to iid bootstrap przykładów, bez zachowania stratyfikacji i bez resamplingu klastrów źródłowych. Nie estymuje wariancji między treningami ani losowaniami XAI. W raporcie zapisujemy to jawnie; bootstrap hierarchiczny/grupowy wymaga odrębnego ustalenia jednostek i celu estymacji.

Każde CI jest punktowe i niekorygowane względem wielu k/metod/strategii. Raport nie tworzy jednoczesnego pasma, p-value ani automatycznego zwycięzcy. Przedział zawierający zero nie dowodzi równoważności metod. Minimalna liczba obserwacji wynosi 2; diagnostyczne CI na dwóch przykładach służy kontroli działania kodu, a nie interpretacji jakości.

## Sparowane różnice

Dla wspólnego ID liczymy d_i = wynik_A(i) - wynik_B(i), a następnie bootstrapujemy średnią wektora d. Każde losowanie zachowuje parę tego samego przykładu. Nie odejmujemy granic dwóch niezależnie policzonych CI.

Znak pozostaje A−B dla obu metryk. Dodatnia różnica comp oznacza większy spadek po usunięciu słów wskazanych przez A; dla suff korzystny kierunek A jest ujemny. Wartości są w skali prawdopodobieństwa, np. różnica 0.02 odpowiada 2 punktom procentowym. Kierunek nie stanowi sam w sobie wniosku o istotności ani przyczynowości.

Porównanie metod wymaga tego samego wariantu/checkpointu i seedu treningu, manifestu treningu, źródłowej wersji próby, metryk/maski/rankingu, środowiska i kodu producenta oraz polityki targetu. Dla każdego wspólnego ID sprawdzane są treść/etykieta/target i zgodność bazowego prawdopodobieństwa. Metoda, jej parametry i seed mogą się różnić. Nie zestawiamy różnych modeli lub seedów treningu jako prostego kontrastu metod na stałym modelu.

Domyślnie zestawy ID muszą być identyczne. Dla szybkiej metody na full i wolnej na slow trzeba jawnie włączyć `--intersection`. Raport podaje n_A, n_B, n_wspólne, hash wspólnych ID i pełne listy pominiętych ID. Łączenie odbywa się po ID, nie po pozycji w pliku. Brakujące rekordy nie są po cichu odrzucane.

## Uruchomienie

W poniższym przykładzie należy zastąpić `ID_A` i `ID_B` identyfikatorami wypisanymi przez runner. Można podać także pełne ścieżki katalogów jobów.

```bash
JOB_A="results/experiments/ID_A"
JOB_B="results/experiments/ID_B"
uv run python scripts/analyze_explanations.py \
  --job "$JOB_A" --job "$JOB_B" \
  --pair "$JOB_A" "$JOB_B" \
  --resamples 1000 --confidence 0.95 --seed 42
```

Bez `--pair` raport zawiera tylko osobne statystyki jobów. `--job` i `--pair A B` można powtarzać. Każdy warunek pary musi być również wymieniony przez `--job`. Zduplikowanie tego samego eksperymentu na liście wejść jest odrzucane.

Dla jawnej części wspólnej dodać `--intersection`. Wyniki diagnostic wymagają `--allow-diagnostic`, a cały taki raport nadal ma zakres diagnostic. Kontrast diagnostic z niediagnostycznym jobem jest odrzucany. `--results-dir` zmienia katalog raportów, a nie znaczenie ani liczebność prób.

API numeryczne:

```python
from eval.bootstrap import bootstrap_mean, paired_mean_difference

mean_ci = bootstrap_mean([0.1, 0.3, -0.2], seed=42, n_resamples=1000)
paired_ci = paired_mean_difference(
    {"a": 0.1, "b": 0.3, "c": -0.2},
    {"c": -0.1, "a": 0.0, "b": 0.2},
    seed=42,
    n_resamples=1000,
)
```

## Integralność i artefakty

Czytnik wymaga końcowego markera publikacji, zgodnego manifestu historycznego, kopii źródeł i poprawnych hashy JSONL/podsumowania. Rekonstruuje `ExperimentIdentity`, sprawdza kolejność/unikalność ID, wybraną próbę, pokrycie siatki metryk i ich algebrę. Dane wejściowe do raportu są przypięte fingerprintami także na granicy publikacji. Do statystyk wystarczą zatwierdzone pliki kanoniczne i kompletna historia runu; ledger postępu nie jest odczytywany.

Raporty znajdują się w `results/statistics/<analysis_id>/statistics.json`. Towarzyszy im `explanation_statistics_run.json` i osobna historia `runs/<run_id>/`. Zapisujemy źródłowe eksperymenty/runy, ustawienia i seed bootstrapu, typ CI, założenie jednostki resamplingu, osobne wyniki każdego joba, pary i audyt dopasowania ID. Duże katalogi analiz są ignorowane przez git.

Powtórzenie identycznej analizy tworzy nowy `run_id` w tej samej definicji analizy. Publikacja tego samego `analysis_id` jest chroniona blokadą procesu, aby wynik i marker pochodziły z jednej zakończonej próby. Hash implementacji jest utrwalany przed resamplingiem i kontrolowany przy finalizacji.

## Weryfikacja

```bash
uv run pytest -q tests/test_bootstrap.py tests/test_explanation_statistics.py
```

42 testy obejmują ręcznie odtworzone losowania, stałą średnią, stałą sparowaną różnicę, odwrócenie znaku A−B i CI, niezależność od kolejności ID i rozmiaru bloku, lokalność RNG, błędne dane, explicit intersection, rozdzielenie seedów/modeli, uszkodzone i nieukończone publikacje, warunki porównań i odmowę diagnostyki bez opt-in. Testy odtwarzają też podmianę wejść, zmianę implementacji podczas resamplingu i równoległą publikację.

Kontrola rzeczywistych zapisów: cztery wcześniejsze diagnostyczne joby BiLSTM EN/PL, po dwa przykłady, random 101 i delete/mask przy k=0/50/100. Utworzono 48 warunkowych przedziałów i 48 kontroli A−A; wszystkie różnice własne oraz ich granice wyniosły dokładnie zero. Nie otwierano modeli ani oryginalnych próbek i nie generowano atrybucji. Raport kontroli: `results/bootstrap_verification.json`; pełny raport ma zakres diagnostic i pozostaje lokalnie w katalogu statistics. To kontrola pipeline’u na 8 przykładach, bez rankingów metod i wniosków badawczych.

Końcowa regresja: 418 przechodzących testów, 3 lokalne skipy CUDA. Lint zmienionych modułów/testów, CLI --help i git diff --check bez błędów. Matematyka i parowanie oraz poprawki wiązania kodu/blokady przeszły niezależny przegląd. Oryginalny ZIP treningowy Colaba pozostaje zgodny z dotychczasowym hashem.
