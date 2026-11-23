# Spotkanie 4 - start ewaluacji

Ocena wierności Transformerów jest gotowa dla SST-2, PolEmo2.0-IN, SNLI i CDSC-E. Importy w `results/*xai_import_verification.json` obejmują po 39 zadań badawczych z seedami treningu 42/43/44, a główne porównanie korzysta z 250 wspólnych wejść na zbiór. Porównanie BiLSTM B z etapu 3 obejmuje 1170 zapisów na celowo dobranych parach walidacyjnych, z dziewięcioma brakami IG. Przed rozszerzeniem macierzy trzeba ustalić, dla których wariantów BiLSTM protokół IG nadaje się do oceny testowej i które kombinacje można uzupełnić bez ponownego liczenia atrybucji Transformerów.

## Podmiana przesłanki

Pierwszy przebieg RQ3 używa wspólnej próby 250 par z `xai/full_v1` dla każdego zadania. Dla każdej pary zachowujemy hipotezę i pierwotnie przewidzianą klasę. Losujemy pięć różnych przesłanek z pełnej wersjonowanej próby XAI tego samego zbioru, pomijając kopie oryginalnej przesłanki po normalizacji odstępów i wielkości liter. Wszystkie modele dostają te same podmiany w obrębie przebiegu. Zapisujemy średnią różnicę prawdopodobieństwa pierwotnej klasy po podmianach, zachowując wyniki ujemne, oraz podsumowanie według oryginalnej etykiety. Model widzący tylko hipotezę służy za kontrolę techniczną: jego wynik ma wynosić zero z dokładnością numeryczną.

```bash
uv run python -m scripts.evaluate_premise_sensitivity --dataset snli --limit 12
uv run python -m scripts.evaluate_premise_sensitivity --dataset cdsc_e --limit 12
```

Usunięcie `--limit 12` uruchamia pełną wspólną próbę. Raport każdego przebiegu zawiera identyfikatory par, model, etykietę, pierwotnie przewidzianą klasę z jej prawdopodobieństwem i różnicę prawdopodobieństwa. Manifest zapisuje wersję danych, checkpointów, kodu i konfiguracji. Wyniki trafiają do `results/large/premise_sensitivity/<dataset>`, a testy krótkie do osobnego katalogu `premise_sensitivity_smoke`.

Pierwszy zestaw modeli obejmuje TF-IDF dla pary i samej hipotezy, BiLSTM A/B z fastText oraz Transformer z seedem 42 dla obu zbiorów. Zmiana przesłanki może zmienić relację semantyczną pary, więc pomiar opisuje reakcję na interwencję i służy do późniejszego zestawienia z udziałem hipotezy w atrybucjach. Funkcja udziału hipotezy pomija cechy bez segmentu i zwraca brak wyniku, gdy całkowita masa atrybucji wynosi zero.

Zweryfikowano na CPU pierwszy przebieg pełnej wspólnej próby dla SNLI i CDSC-E: po 250 par, pięć modeli i pięć podmian na parę. Zapisano po 1250 rekordów na zbiór. Kontrola TF-IDF widząca wyłącznie hipotezę miała bezwzględną zmianę poniżej 1e-7 w obu zbiorach.

## Atrybucje a reakcja na podmianę

Dla DistilBERT na SNLI i HerBERT na CDSC-E (seed treningu 42) połączyliśmy po 13 konfiguracji XAI z wynikami podmian. Skrypt sprawdza odciski plików checkpointu i danych oraz zgodność identyfikatora, treści, etykiety i klasy docelowej. We wszystkich konfiguracjach wykorzystano po 250 par. Zapisaliśmy po 3250 rekordów na zbiór. Konfiguracje różniące się seedem metody korzystają z tych samych par, więc w podsumowaniach każda konfiguracja ma własny wynik.

```bash
uv run python -m scripts.analyze_premise_attributions --dataset snli
uv run python -m scripts.analyze_premise_attributions --dataset cdsc_e
```

Korelację rang Spearmana liczymy między udziałem bezwzględnych atrybucji hipotezy a spadkiem prawdopodobieństwa pierwotnej klasy ze znakiem. Ujemna korelacja oznacza, że pary z większym udziałem hipotezy miały zwykle mniejszy spadek po podmianie. Dla SNLI największą ujemną korelację miało LIME (od -0,46 do -0,44 zależnie od seedu metody), a dla CDSC-E okluzja (-0,57). Losowy ranking na CDSC-E też miał ujemną korelację (od -0,13 do -0,07). To opis zależności dla jednego checkpointu na zbiór. Raport zapisuje wynik dla każdej konfiguracji w `results/large/premise_attributions/<dataset>/summary.json`.

## Przedziały i grupy według pewności

Dla każdego zbioru dzielimy pary według mediany maksymalnego prawdopodobieństwa modelu TF-IDF widzącego wyłącznie hipotezę. Wartości równe medianie trafiają do grupy o wyższej pewności. W obu zbiorach powstały grupy po 125 par. Dla każdej grupy zapisujemy liczebności klas, trafność TF-IDF i Transformera, średni spadek po podmianie oraz udział atrybucji hipotezy i korelację Spearmana osobno dla każdej konfiguracji XAI.

Przedziały 95% liczymy metodą percentylową z 1000 losowań par z powtórzeniami (seed 42). W każdym losowaniu rangi obu miar liczymy od nowa. Przedziały opisują zmienność po parach przy ustalonych checkpointach, grupach i podmianach. Interpretacja zakłada niezależność par i dotyczy każdego przedziału z osobna.

W SNLI model widzący tylko hipotezę osiąga 79,2% trafności w grupie wyższej pewności i 44,8% w grupie niższej. Średni spadek prawdopodobieństwa Transformera po podmianie wynosi odpowiednio 49,1 i 57,1 p.p. W CDSC-E trafność TF-IDF wynosi odpowiednio 75,2% i 72,8%, a średni spadek Transformera 26,2 i 19,9 p.p. W CDSC-E grupa o wyższej pewności obejmuje 95 par neutralnych na 125, a grupa o niższej 91 na 125. Porównanie grup jest opisowe i może odzwierciedlać różnice w składzie grup.

Na pełnych próbach 95% przedział dla korelacji LIME w SNLI (seed metody 103) wynosi od -0,54 do -0,36, a dla okluzji w CDSC-E od -0,66 do -0,46. Dla losowego rankingu na CDSC-E przy seedzie 101 przedział wynosi od -0,26 do -0,02. Pełne zestawienie zachowuje pozostałe seedy i wyniki w obu grupach.

```bash
uv run python -m scripts.summarize_premise_attributions --dataset snli
uv run python -m scripts.summarize_premise_attributions --dataset cdsc_e
```

Podsumowania i manifesty trafiają do `results/large/premise_attribution_groups/<dataset>/`. Zakładka „Artefakty NLI” korzysta z eksportu tych podsumowań do statycznego pliku aplikacji. Eksport odtwarza polecenie `uv run python -m scripts.export_web_premise_artifacts`.

## Wyniki według etykiety

To samo polecenie zapisuje osobny plik `results/large/premise_attribution_groups/<dataset>/by_label.json`. Dzielimy pary według rzeczywistej etykiety oryginalnej pary. Spadek nadal dotyczy prawdopodobieństwa klasy przewidzianej przez model dla tej pary. Bootstrap losuje pary w obrębie klasy i zachowuje osobne wyniki każdej metody oraz seedu.

W SNLI średni spadek wynosi 76,8 p.p. dla wynikania (86 par, przedział 95% od 69,4 do 83,5), 66,4 p.p. dla neutralności (82 pary, od 58,0 do 73,5) i 15,0 p.p. dla sprzeczności (82 pary, od 8,9 do 21,8). W CDSC-E wynosi odpowiednio 76,2 p.p. (48 par, od 63,9 do 87,7), 4,1 p.p. (186 par, od 1,2 do 7,4) i 83,8 p.p. (16 par, od 63,6 do 98,2).

Dla LIME w SNLI (seed 103) korelacje w obrębie klas wynoszą odpowiednio -0,32, -0,27 i -0,14. Dla okluzji w CDSC-E wynoszą -0,57, -0,30 i -0,24. W obu przykładach przedział dla sprzeczności obejmuje zero, a na CDSC-E jest szeroki (od -0,69 do 0,33). Zbiorcze korelacje mogą częściowo odzwierciedlać różnice między klasami. Wyniki opisują reakcję na pięć zapisanych podmian na parę dla checkpointu z seedem 42.

## Zgodność słów z modelem widzącym tylko hipotezę

Porównujemy ranking atrybucji Transformera z rankingiem bezwzględnych współczynników TF-IDF dla tej samej klasy, którą Transformer przewidział przed podmianą. Wspólną pulę tworzą pełne słowa hipotezy obecne w słowniku unigramów TF-IDF. Pomijamy fragmenty obciętych słów, interpunkcję i n-gramy wielowyrazowe. Przy powtórzeniach słowa bierzemy największą bezwzględną atrybucję. Remisy w top 3 rozstrzygamy alfabetycznie.

Dla każdej pary liczymy udział wspólnych słów w top 3, jeśli wspólna pula ma co najmniej cztery słowa. Korelację rang liczymy dla co najmniej trzech słów. Stałe rankingi pomijamy. Zapisujemy liczby par wykorzystanych w każdej mierze i raportujemy wyniki osobno dla każdej metody i seedu.

```bash
uv run python -m scripts.analyze_premise_attributions --dataset snli --compare-words
uv run python -m scripts.analyze_premise_attributions --dataset cdsc_e --compare-words
```

Wyniki trafiają do `results/large/hypothesis_word_agreement/<dataset>/`. Dla SNLI porównanie top 3 objęło 227 par na konfigurację, a dla CDSC-E 244. W SNLI IG osiągnęło średnią zgodność 53,2%, a ranking losowy od 51,1% do 53,2% zależnie od seedu. W CDSC-E IG osiągnęło 36,2%, a ranking losowy od 37,7% do 39,1%. To porównanie opisowe na ograniczonej wspólnej puli słów dla checkpointów Transformerów z seedem treningu 42.

## Powtórzenie dla seedów 43 i 44

Dla DistilBERT na SNLI i HerBERT na CDSC-E powtórzyliśmy pomiar na tych samych 250 parach i z tym samym harmonogramem pięciu podmian na parę. Skrypt sprawdza zgodność danych, liczby podmian i ziarna losowania z manifestem seedu 42. Do każdego checkpointu dołączamy jego 13 zapisanych konfiguracji XAI po weryfikacji tożsamości wag, par i klasy docelowej. Seedy treningu raportujemy oddzielnie.

```bash
for dataset in snli cdsc_e; do
  for training_seed in 43 44; do
    uv run python -m scripts.evaluate_premise_sensitivity --dataset "$dataset" --training-seed "$training_seed"
    uv run python -m scripts.analyze_premise_attributions --dataset "$dataset" --training-seed "$training_seed"
  done
done
```

Wyniki i manifesty znajdują się w podkatalogach `seed43` i `seed44` odpowiednio w `results/large/premise_sensitivity/<dataset>/` oraz `results/large/premise_attributions/<dataset>/`.

Dla seedów 42, 43 i 44 średni spadek wyniósł odpowiednio 53,1, 50,4 i 54,5 p.p. w SNLI oraz 23,0, 22,4 i 22,0 p.p. w CDSC-E. We wszystkich trzech przebiegach najmniejszy spadek w SNLI dotyczył sprzeczności (od 9,7 do 15,0 p.p.), a w CDSC-E neutralności (od 2,4 do 4,1 p.p.). W CDSC-E kolejność wynikania i sprzeczności zmieniła się przy seedzie 44, a próbka sprzeczności liczyła 16 par.

Korelacja Spearmana dla LIME w SNLI (seed metody 103) wyniosła kolejno -0,46, -0,42 i -0,35. Dla okluzji w CDSC-E wyniosła -0,57, -0,55 i -0,53. W każdym z sześciu przebiegów wszystkie 13 konfiguracji XAI miało po 250 dopasowanych par i zgodne klasy docelowe. Zakresy między seedami są opisowe i dotyczą tych samych par testowych.

## Koszt metod a wierność Transformerów

Tabela `results/xai_cost_vs_faithfulness.csv` łączy po siedem metod na czterech zbiorach. Każdy wiersz zawiera średni czas wyjaśnienia oraz osobno średni czas całej siatki comp./suff. na 10 celowo dobranych przykładach walidacyjnych o różnej długości na Tesli T4. Wierność przy 20% słów dla usuwania i maskowania pochodzi z 250 wspólnych przykładów testowych. Eksport sprawdza zgodność checkpointu i ustawień metody między pomiarem czasu a pomiarem wierności. Wykorzystuje seed treningu 42 i seed metody 101 dla LIME, SHAP i rankingu losowego.

```bash
uv run python -m scripts.export_xai_cost_vs_faithfulness
```

Dla SNLI średni czas wyjaśnienia na próbie walidacyjnej wyniósł 0,12 s dla okluzji, 0,91 s dla LIME i 3,34 s dla SHAP. Przy usuwaniu 20% słów LIME miało wyższą comprehensiveness (92,0 p.p.), a SHAP niższą sufficiency (7,8 p.p.). Na PolEmo2.0-IN średnie czasy LIME i SHAP wyniosły 4,98 s oraz 13,86 s. Czasy uwzględniają koszt pierwszego wywołania metody po rozgrzaniu predykcji. Próba długości i środowisko mogą się różnić między zbiorami, więc porównania kosztu interpretujemy w obrębie zbioru. Pomiary nie szacują średniego czasu na całej populacji testowej.

Zakładka „Wierność wyjaśnień” pokazuje tę tabelę dla wybranego zbioru i strategii. Porównanie jest dostępne przy seedzie treningu 42 i seedzie metod losowych 101. Eksport `uv run python -m scripts.export_web_faithfulness` korzysta z zapisanego CSV i sprawdza, czy wartości comp./suff. przy 20% są zgodne z krzywymi w aplikacji.

## Pokrycie BiLSTM

Mamy wyniki klasyfikacji dla 15 wariantów BiLSTM i trzech seedów, łącznie 45 checkpointów. Porównanie metod XAI na celowo dobranych parach walidacyjnych obejmuje pięć wariantów B dla SNLI i CDSC-E, po trzy seedy na wariant. Dla IG dostępnych było 81 z 90 par model-wejście. Do pełnej macierzy XAI BiLSTM brakuje ewaluacji na wspólnej próbie testowej. Pierwszy krok to ustalenie protokołu IG dla wariantu B na większej próbie oraz sprawdzenie kosztu metod na wariantach A i B.

## Rozszerzona walidacja IG dla BiLSTM B

Sprawdziliśmy BiLSTM B z fastText i seedem 42 na 12 nowych parach walidacyjnych SNLI i 12 CDSC-E. Każda próba jest rozłączna z sześcioma wcześniejszymi parami danego zbioru. Nowe pary wybraliśmy deterministycznie według rang długości, z puli wyznaczonej przed obliczeniami. Surowe długości wyniosły 15–38 tokenów w SNLI i 16–38 w CDSC-E. Zachowaliśmy oryginalną klasę docelową, bazę PAD, obliczenia CPU/float64, drabinę Gaussa-Legendre’a 256–4096, limit 180 s na przypadek oraz wcześniejsze kryteria zupełności i stabilności atrybucji. Dla nowych par nie było niezależnej referencji Simpsona.

Wszystkie 24 pary spełniły kryteria. W SNLI wszystkie 12 przypadków zaakceptowano na poziomie 1024 punktów. W CDSC-E jedenaście przypadków zaakceptowano na poziomie 1024, a jeden na poziomie 2048. Mediany czasu procesu wyniosły 29,4 s dla SNLI i 28,9 s dla CDSC-E. Pomiar obejmuje uruchomienie procesu i ładowanie modelu, a kolejki obu zbiorów działały równolegle. Wynik dotyczy wybranych checkpointów i zakresu długości na walidacji. Pełna kwalifikacja pozostałych wariantów, seedów i dłuższych wejść pozostaje otwarta.

```bash
uv run python scripts/validate_bilstm_ig_expansion.py --dataset snli --run
uv run python scripts/validate_bilstm_ig_expansion.py --dataset cdsc_e --run
```

Polecenie bez `--run` odczytuje i sprawdza zapisany stan. Plany, indeksy i wyniki pojedynczych par trafiają do `results/large/bilstm_ig_expansion/<dataset>/`. Kolejka wznawia pracę od pierwszego niezapisanego przypadku.

## Koszt metod XAI dla BiLSTM A i B

Zmierzyliśmy koszt siedmiu konfiguracji na CPU z czterema wątkami Torch. Użyliśmy checkpointów A i B z fastText i seedem treningu 42. Oba modele w obrębie zbioru dostały tych samych sześć par wybranych według długości z rozszerzonej próby walidacyjnej. Każde wyjaśnienie dotyczy oryginalnie przewidzianej klasy danego modelu. Pomiar obejmuje IG przy 50 krokach z Captum, gradient × wejście, okluzję przez usuwanie i maskowanie, ranking losowy, LIME przy 500 próbach i SHAP z budżetem 2049. Metody losowe używają seedu 101.

Osobno mierzymy czas wyjaśnienia i czas pełnej siatki comp./suff. dla usuwania i maskowania. Pomiar zaczyna się po rozgrzaniu predykcji i obejmuje pierwsze wywołanie każdej metody. Modele uruchamiano w stałej kolejności A, B. Czasy mają charakter opisowy i dotyczą małej próby o długości 15–38 tokenów w SNLI i 16–38 w CDSC-E. IG przy 50 krokach to ustawienie interaktywne. Adaptacyjna kwalifikacja numeryczna IG ma osobny pomiar i inne granice pomiaru czasu.

Na SNLI średni czas wyjaśnienia A i B wyniósł odpowiednio 0,29 i 0,45 s dla IG, 0,15 i 0,18 s dla LIME oraz 0,55 i 0,75 s dla SHAP. Na CDSC-E wyniósł 0,33 i 0,35 s dla IG, 0,15 i 0,17 s dla LIME oraz 0,61 i 0,68 s dla SHAP. Średni czas całej siatki comp./suff. w warunkach tego przebiegu mieścił się między 13 i 37 ms na parę.

```bash
uv run python -m scripts.benchmark_bilstm_xai --dataset snli
uv run python -m scripts.benchmark_bilstm_xai --dataset cdsc_e
```

W katalogu `results/large/bilstm_xai_cost/<dataset>/` zapisano 84 rekordy na zbiór, podsumowanie i manifest wiążący wyniki z checkpointami oraz planem walidacji. Do ewaluacji na teście pozostaje określenie zakresu, w jakim stosujemy adaptacyjny protokół IG i jak raportujemy jego pokrycie.

## Porównanie A/B na wspólnej próbie testowej

Porównanie obejmuje BiLSTM A i B z fastText i seedem treningu 42 na tych samych 250 parach testowych na zbiór. Pierwsza seria obejmuje ranking losowy (seed 101), gradient × wejście oraz okluzję przez usuwanie i przez maskowanie. Każdy model wyjaśnia własną pierwotnie przewidzianą klasę. Różnicę B minus A liczymy na sparowanych identyfikatorach przykładów, z 1000 resamplami bootstrap. Przedziały 95% są warunkowe względem dwóch checkpointów, a kontrasty obejmują też różnice w ich przewidywaniach i strojeniu.

```bash
uv run python -m scripts.evaluate_bilstm_ab --dataset snli --phase fast
uv run python -m scripts.evaluate_bilstm_ab --dataset cdsc_e --phase fast
```

Wyniki, manifesty i stan wznowienia trafiają do `results/large/bilstm_ab_test/<dataset>/`. Eksport `fast_paired.json` zawiera średnie A i B oraz sparowane różnice dla progów 1, 5, 10, 20 i 50%, obu perturbacji i obu metryk. Osobna faza `--phase slow` obejmuje LIME i SHAP. Ilościowa ocena IG dla B wymaga adaptacyjnej kwalifikacji numerycznej.

Pierwsza seria zakończyła 16 przebiegów i dała 80 sparowanych kontrastów na zbiór. Dla okluzji przez usuwanie, ocenianej przy usuwaniu 20% słów, różnica B minus A w comprehensiveness wyniosła 7,3 p.p. na SNLI (95% od 3,9 do 10,4) i 20,2 p.p. na CDSC-E (od 16,3 do 24,2). W tym samym ustawieniu sufficiency wzrosła w B o 7,6 p.p. na SNLI i 19,5 p.p. na CDSC-E. Wyższa wartość comp. oznacza większy spadek po usunięciu wskazanych słów, a wyższa suff. oznacza większy spadek po pozostawieniu tylko wskazanych słów.

## LIME i SHAP na wspólnej próbie A/B

Druga seria korzysta z tych samych 250 par testowych na zbiór, checkpointów fastText z seedem treningu 42 i seedu metody 101. LIME ma budżet 500 próbek, a SHAP 2049 ocen. Obie metody budują ranking z perturbacji przez usuwanie. Wierność gotowego rankingu mierzymy przez usuwanie oraz maskowanie dla pięciu progów. Wyjaśniana klasa pozostaje pierwotną predykcją danego checkpointu.

```bash
uv run python -m scripts.evaluate_bilstm_ab --dataset snli --phase slow
uv run python -m scripts.evaluate_bilstm_ab --dataset cdsc_e --phase slow
```

Zakończono osiem przebiegów. Plik `slow_paired.json` zawiera 40 kontrastów na zbiór. Wszystkie mają po 250 par. W niezależnej kontroli ponownie obliczyliśmy średnie różnice i przedziały bootstrap z rekordów pojedynczych par oraz potwierdziliśmy zgodność wejść i klas docelowych z pierwszą serią.

Przy progu 20% i usuwaniu słów comprehensiveness wzrosła w B względem A o 10,4 p.p. dla LIME i 7,4 p.p. dla SHAP na SNLI oraz o 22,4 i 17,1 p.p. na CDSC-E. Sufficiency po usuwaniu wzrosła dla obu metod na obu zbiorach. Dla SHAP na SNLI jej przedział 95% obejmował zero (od -0,2 do 7,8 p.p.). Przy maskowaniu sufficiency spadła dla LIME i SHAP odpowiednio o 14,4 i 15,1 p.p. na SNLI oraz 44,9 i 45,6 p.p. na CDSC-E. W opisowej kontroli na parach, dla których A i B przewidziały tę samą klasę, znaki tych kontrastów pozostały zgodne (178 par SNLI i 185 par CDSC-E).

## Pilotaż adaptacyjnego IG na wspólnej próbie testowej A/B

Z 250 wspólnych par testowych na zbiór wybieramy osiem unikalnych par według równomiernie rozmieszczonych rang długości. Zapisujemy ich oryginalne identyfikatory i używamy dokładnie tych samych par dla A i B. Pilotaż obejmuje fastText, seed treningu 42 i oryginalną klasę przewidzianą przez każdy checkpoint. Zachowujemy bazę PAD, CPU/float64, drabinę Gaussa-Legendre’a 256–4096, progi dotychczasowych kontroli i limit 180 s na przypadek. Wybór według długości ma sprawdzić działanie procedury na różnych długościach i obejmuje skrajne przypadki.

```bash
uv run python scripts/validate_bilstm_ab_ig_test.py --dataset snli --run
uv run python scripts/validate_bilstm_ab_ig_test.py --dataset cdsc_e --run
```

Plany i wyniki trafiają do `results/large/bilstm_ab_ig_test/<dataset>/`. Polecenie bez `--run` audytuje stan. Po przerwaniu `--run` wznawia kolejkę od niezapisanych przypadków. Raportujemy osobno akceptację, niepowodzenie numeryczne, timeout i błąd wykonania. Pilotaż mierzy pokrycie numeryczne, a pełny kontrast wierności IG wymaga osobnego przebiegu.

Zaakceptowano wszystkie 32 pomiary, po osiem dla każdej kombinacji zbioru i architektury. W 31 przypadkach wystarczyło 1024 punktów całkowania. Jedna para CDSC-E w modelu B wymagała 2048 punktów. Mediany czasu procesu, wraz z ładowaniem modelu i kontrolami, wyniosły od 26,5 do 27,9 s w czterech kombinacjach. Hashe wszystkich zapisanych przypadków są zgodne z indeksami. Sprawdziliśmy również zgodność wejść i klas docelowych z wcześniejszą ewaluacją A/B na wspólnej próbie.

Wynik obejmuje osiem celowo dobranych par na zbiór i seed treningu 42. Pokrycie pełnych 250 par i końcowy pomiar comp./suff. dla IG pozostają do sprawdzenia. Wyjaśnienia z błędem numerycznym lub timeoutem należy uwzględniać w mianowniku pokrycia, a kontrasty liczyć na parach zaakceptowanych dla obu checkpointów.

## Wierność adaptacyjnego IG na parach testowych A/B

Na ośmiu parach pilotażowych na zbiór policzyliśmy comp. i suff. dla obu checkpointów fastText (seed 42). Do rankingu użyliśmy atrybucji logitu z zachowaniem znaku, zsumowanych po pozycjach tego samego słowa. Metryki mierzą zmianę prawdopodobieństwa klasy pierwotnie przewidzianej przez dany model. Sprawdziliśmy usuwanie i maskowanie przez `<unk>` dla 1, 5, 10, 20 i 50% widocznych słów oraz oba końce skali (0 i 100%). Pełne wiersze i średnie zapisują się w `faithfulness.json` obok indeksu pilotażu.

Dla progu 20% różnice B minus A po usunięciu słów wyniosły +3,7 p.p. comp. i +10,8 p.p. suff. na SNLI oraz +38,4 i +8,5 p.p. na CDSC-E. Wyższa comp. wskazuje, że usunięcie wskazanych słów silniej osłabia pierwotną predykcję B. Wyższa suff. oznacza, że samo pozostawienie wskazanych słów gorzej ją odtwarza. Przy maskowaniu comp. wzrosła o 4,7 i 24,8 p.p., a suff. spadła o 15,5 i 31,4 p.p. odpowiednio na SNLI i CDSC-E. Na siedmiu parach SNLI, dla których modele przewidziały tę samą klasę, mała dodatnia różnica comp. dla usuwania zmieniła znak (-0,8 p.p.). Wszystkie osiem par CDSC-E miało zgodne klasy. To opis celowo dobranych par, bez wniosku o przewadze na pełnej próbie.

Pełna kolejka zamraża 250 wspólnych par na zbiór i planuje 500 przypadków A/B. Importuje 16 zaakceptowanych przypadków pilotażu tylko przy zgodnych identyfikatorach, modelach, wejściach, klasach i ustawieniach całkowania. Zapisuje wynik po każdym przypadku i po restarcie podejmuje kolejkę od pierwszej brakującej pozycji. Raport wymaga próby wykonania wszystkich zaplanowanych przypadków. W mianowniku pokrycia pozostają timeouty i błędy numeryczne, a średnie A/B liczymy na parach zaakceptowanych po obu stronach. Raport pokazuje też osobno pary ze zgodną przewidzianą klasą.

```bash
uv run --no-sync python scripts/evaluate_bilstm_ab_ig.py --dataset snli --pilot --metrics
uv run --no-sync python scripts/evaluate_bilstm_ab_ig.py --dataset snli --run --max-new-cases 500
uv run --no-sync python scripts/evaluate_bilstm_ab_ig.py --dataset snli --metrics
```

Dla CDSC-E podajemy `--dataset cdsc_e`. W pełnej kolejce pominięcie `--run` i `--metrics` sprawdza stan bez obliczania nowych przypadków. Plany, stany i raporty pełnej serii są w `results/large/bilstm_ab_ig_full/<dataset>/`.

Sprawdzenie kolejki na rzeczywistych checkpointach dało po 17 zaakceptowanych przypadków na zbiór: 16 z pilotażu i jeden nowy. Następnie uruchomiono pełne kolejki dla obu zbiorów.

- [x] Zakończono i zweryfikowano pełną ewaluację IG BiLSTM A/B. Na SNLI zaakceptowano po 250 przypadków dla A i B. Na CDSC-E zaakceptowano 246 dla A i 250 dla B. Sparowane wyniki obejmują odpowiednio 250 i 246 par. Przy progu 20% wariant B ma wyższe comp. przy usuwaniu i maskowaniu. Suff. wzrasta przy usuwaniu i spada przy maskowaniu.
- [x] Przeniesiono końcowe wyniki IG BiLSTM A/B do prezentacji na spotkanie 4.
- [x] Analizę podmian przesłanki i artefaktów hipotezy (RQ3) przeniesiono do raportu na podstawie gotowych wyników.

## Zgodność z ludzkimi zaznaczeniami w e-SNLI

Porównaliśmy zapisane atrybucje DistilBERT z seedem treningu 42 z zaznaczeniami w teście ERASER e-SNLI. Dopasowanie wymagało identycznej kolejności tokenów rozdzielonych białymi znakami w obu zdaniach, zgodności etykiety i pełnej widoczności słów. Na wspólnej próbie SNLI 3 z 250 par nie miały dopasowania, a na kolejnych 35 model przewidział inną klasę niż ta, której dotyczą zaznaczenia. Wszystkie 13 konfiguracji XAI porównujemy na tych samych 212 pozostałych parach.

Kropki dołączone do końca słowa pomijamy zarówno w zaznaczeniach ludzi, jak i w puli pozycji dla metod. Dla każdej pary wybieramy 20% pozostałych pozycji o najwyższych atrybucjach ze znakiem, zaokrąglając ich liczbę w górę. Pozycje rozróżniamy według segmentu i offsetu. Obliczamy precision, recall i IoU dla całej pary oraz dla każdej części pary, filtrując ten sam wybór do przesłanki lub hipotezy. Pomijamy niezdefiniowane wyniki, gdy odpowiedni mianownik wynosi zero, i zapisujemy faktyczną liczebność dla każdej miary. Raport zawiera osobne wyniki dla klas oraz punktowe przedziały bootstrap z 1000 losowań par.

Dla całych par najwyższe średnie IoU miało LIME z seedem 102 (30,1%, przedział 95% od 27,7 do 32,3%). Attention rollout osiągnęło 26,7%, a ranking losowy od 11,3 do 12,7% zależnie od seedu. To zestawienie zgodności z zaznaczeniami ludzi przy ustalonym checkpointcie i progu, na parach z poprawną predykcją modelu. Wierność mierzymy osobno.

```bash
uv run --no-sync python -m scripts.evaluate_esnli_agreement \
  --annotations /ścieżka/do/eraser_esnli-test.arrow \
  --output results/large/esnli_agreement/report.json \
  --web-output web/public/xai-esnli-agreement.json
```

- [x] Policzono zgodność e-SNLI na wspólnej próbie SNLI z zapisanych atrybucji.
- [x] Przeniesiono zweryfikowane wyniki e-SNLI do raportu LaTeX.
- [x] Zakładka e-SNLI pokazuje wyniki według klasy i segmentu oraz pozwala przeglądać wszystkie 212 ocenionych par z adnotacjami i zapisanymi zaznaczeniami metod. Dwie pary z raportu są oznaczone na liście.

## Pilotaż ablacji IG dla Transformerów

Na walidacji wybieramy losowo po dwa wejścia z każdej klasy, z seedem losowania 42. Na każdym zbiorze używamy checkpointu Transformera z seedem treningu 42. Wszystkie warunki mają te same wejścia i objaśniają tę samą pierwotnie przewidzianą klasę. Referencja to Captum z regułą punktu środkowego, baseline PAD, agregacja sumą, logit i 50 kroków. Zmieniamy po jednym ustawieniu: agregację na średnią lub maksimum bezwzględne z zachowaniem znaku, baseline na wektor zerowy lub średni embedding treningowy, logit na prawdopodobieństwo, a liczbę kroków na 16, 32, 64 lub 128.

Średni embedding to średnia wektorów checkpointu ważona liczbą wystąpień tokenów treści w lokalnym zbiorze treningowym, przy natywnym limicie długości modelu. Wykluczamy padding i identyfikatory specjalne z wyjątkiem UNK. Wzdłuż ścieżki IG zachowujemy oryginalne maski i embeddingi tokenów strukturalnych. Comp. i suff. liczymy dla usuwania i maskowania w progach 1, 5, 10, 20 i 50%. Raport zapisuje wyniki pojedynczych wejść, sparowane różnice względem referencji i punktowe przedziały bootstrap. Błąd zupełności mierzymy przed agregacją podsłów i interpretujemy w jednostkach wyjaśnianej wielkości. Przedziały z tej małej, zbalansowanej próby służą diagnostyce.

```bash
for dataset in sst2 snli polemo2 cdsc_e; do
  uv run --no-sync python -m scripts.evaluate_transformer_ig_ablations --dataset "$dataset"
done
```

Wyniki pilotażu trafiają do `results/large/transformer_ig_ablations/val_per_class_2/`.

Przy usuwaniu 20% pozycji zmiana baseline'u z PAD na zero zwiększyła średnie comp. na SST-2 o 20,7 p.p., a na SNLI zmniejszyła je o 49,4 p.p. na zbadanych wejściach. Dla SNLI zwiększenie liczby kroków z 50 do 128 obniżyło średni bezwzględny błąd zupełności z 1,151 do 0,038 logitu, bez zmiany średnich comp. i suff. przy tym progu i usuwaniu. Są to obserwacje z pilotażu na czterech wejściach SST-2 i sześciu parach SNLI.

Pilotaż zakończył się dla wszystkich czterech zbiorów. Zwiększenie liczby kroków z 50 do 128 zmniejszyło średni bezwzględny błąd zupełności również na CDSC-E (z 0,799 do 0,114 logitu) i PolEmo2.0-IN (z 1,178 do 0,162). Zakończono rozszerzoną próbę z `--per-class 8` (16, 24, 32 i 24 wejścia odpowiednio dla SST-2, SNLI, PolEmo2.0-IN i CDSC-E). Każda większa próba zawiera wejścia z pilotażu. Wyniki i logi trafiają do `results/large/transformer_ig_ablations/val_per_class_8/`.

W rozszerzonej próbie zwiększenie liczby kroków z 50 do 128 zmniejszyło średni błąd zupełności na wszystkich zbiorach. Efekty zmiany baseline’u z PAD na zero przy usuwaniu 20% pozycji osłabły względem pilotażu. Wyniki, porównanie prób i ograniczenia trafiły do raportu, a zakładka „Ablacje” pokazuje wszystkie warianty oraz oba sposoby perturbacji. Eksport do aplikacji odtwarza `uv run --no-sync python -m scripts.export_web_ig_ablations`.

- [x] Przygotowano prezentację końcową i plan mówienia, w tym scenariusz demonstracji. Materiały są w `report/prezentacje/spotkanie4/`.
- [ ] Przećwiczyć prezentację i demonstrację.


## Weryfikacja hipotez H1–H4

- [x] Porównano rollout i surową uwagę z IG na SST-2 i SNLI dla trzech treningów DistilBERT. Wyniki według znaku i wartości bezwzględnej IG są w `results/attention_agreement.json`.
- [x] Odtworzono usuwanie i maskowanie dla siedmiu metod na 250 wejściach każdego zbioru i sprawdzono związek różnic nietypowości leksykalnej z reakcją modelu. Wyniki są w `results/perturbation_shift.json`.
- [x] Porównano perturbację przesłanki i hipotezy przy takim samym budżecie słów wybranych przez IG. Wyniki dla SNLI i CDSC-E są w `results/nli_segment_perturbation.json`.

- [x] Powtórzono ablacje IG na niezależnych 96 wejściach testowych z czterech zbiorów i porównano redukcję wymiarów embeddingu. Zweryfikowane podsumowanie jest w `results/transformer_ig_test_ablations.json`.
