# [Socher i in., 2013] Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank

**Link:** https://aclanthology.org/D13-1170 (PDF: https://aclanthology.org/D13-1170.pdf), EMNLP 2013, s. 1631-1642. Zbiór, kod i demo: nlp.stanford.edu/sentiment (adres podany w pracy, nie sprawdzałem)  
**Data czytania:** 2026-10-11  
**Status:** przeczytany dokładnie (cały tekst główny, Tabele 1-3). Materiału dodatkowego (supplementary), do którego praca odsyła w sprawie zbierania danych i dodatkowych przykładów, nie widziałem. Rysunków nie widziałem jako obrazów: Fig. 1, 7 i 9 (drzewa z etykietami) znam z etykiet wyciągniętych z PDF, a z Fig. 2, 6, 8 i 10 (wykresy) mam tylko podpisy i opis w tekście, bo osie w wyciągu są nieczytelne.  
**Grupa tematyczna:** dane (zbiór SST), pomocniczo model (rekurencyjne sieci na drzewach, u nas nieużywane)

---

## Problem i teza

Wektorowe reprezentacje pojedynczych słów nie oddają znaczenia dłuższych fraz, a rozwój modeli kompozycyjnych hamował brak dużego zbioru z etykietami na poziomie fraz. Autorzy wprowadzają Stanford Sentiment Treebank (SST): 11 855 zdań z recenzji filmowych, sparsowanych w drzewa składniowe, z etykietami sentymentu dla 215 154 fraz (każda oceniona przez 3 osoby). Proponują też Recursive Neural Tensor Network (RNTN), model liczący wektor frazy od liści do korzenia jedną, tensorową funkcją kompozycji. Teza: połączenie nowego zbioru i nowego modelu daje lepsze wyniki na sentymencie, w tym na negacji i na zdaniach z "but", niż modele nieuwzględniające kolejności słów.

## Metoda

Z naszego punktu widzenia ważniejsza jest procedura budowy zbioru niż model.

**Zbiór:**

- **Źródło:** zdania z recenzji filmowych rottentomatoes.com ze zbioru Pang i Lee (2005), 10 662 zdań. Tekst przetworzono, usunięto pozostałe znaczniki HTML i zdania nie po angielsku, całość sparsowano parserem Stanford. W ok. 1100 przypadkach parser dzieli fragment na kilka zdań, stąd 11 855 zdań zamiast 10 662 (moje połączenie liczb, praca podaje obie, ale nie łączy ich wprost).
- **Etykietowanie:** Amazon Mechanical Turk, wszystkie 215 154 frazy (od pojedynczych słów po całe zdania). Frazy losowane z całego zbioru i pokazywane pojedynczo, **bez kontekstu zdania**, żeby kolejność nie wpływała na ocenę. Annotator używa suwaka o 25 wartościach, ustawionego początkowo na "neutralny".
- **Klasy:** autorzy zauważają, że annotatorzy używali głównie pięciu pozycji (negatywny, trochę negatywny, neutralny, trochę pozytywny, pozytywny), dlatego sprowadzają skalę do **5 klas** ("fine-grained"). Jak dokładnie łączy się trzy oceny i jak z 25 wartości powstaje 5 klas, w tekście głównym nie ma.
- **Wersja binarna:** pomija się klasę neutralną (ok. 20% zdań), tekst nie podaje progu, który rozdziela klasy pozytywne i negatywne.

**Model RNTN (tylko dla zrozumienia, nie bierzemy):**

- Słowa to wektory d-wymiarowe (inicjalizacja losowa z U(-0,0001; 0,0001), **bez wstępnie wytrenowanych embeddingów**), frazy powstają z drzewa binarnego: $p = f\big([b;c]^\top V^{[1:d]} [b;c] + W[b;c]\big)$, $f=\tanh$. Standardowy RNN to szczególny przypadek dla $V=0$.
- Na każdym węźle jest softmax na 5 klas, strata to entropia krzyżowa sumowana po węzłach z regularyzacją, uczenie AdaGrad ("backprop through structure"). Model **wymaga drzewa składniowego** zdania w czasie treningu i testu.
- Porównywane: NB, SVM, bigramowy NB (BiNB), uśrednione wektory słów (VecAvg, bez kolejności), RNN, MV-RNN.

## Dane i konfiguracja eksperymentów

- **Podział zdań (s. 1637):** trening 8544, dev 1101, test 2210 (razem 11 855, zgadza się). Wersja binarna po usunięciu neutralnych: 6920 / 872 / 1821 (razem 9613, czyli ok. 19% usuniętych, zgodnie z "about 20%").
- **Miary:** dokładność 5-klasowa i binarna, liczona dwojako: dla **wszystkich węzłów** (frazy każdej długości) i dla **samego korzenia** (całe zdania).
- **Strojenie:** po dev (regularyzacja, rozmiar wektora, współczynnik uczenia, batch). Najlepsze wymiary wektorów 25-35, batch 20-30. Autorzy wnioskują stąd, że RNTN nie wygrywa dzięki większej liczbie parametrów. Bez nieliniowości modele rekurencyjne tracą ponad 5% dokładności.
- **Analizy lingwistyczne** (osobno od Tabeli 1): zdania typu "X but Y" (131 przypadków), negacja zdań pozytywnych (21 zdań i ich negacje), negacja zdań negatywnych, lista najbardziej pozytywnych i negatywnych n-gramów (Tabela 3, Fig. 10).

## Wyniki i wnioski

- **Tabela 1 (dokładność %):**

|Model|5 klas, wszystkie węzły|5 klas, korzeń|binarnie, wszystkie węzły|binarnie, korzeń|
|---|---|---|---|---|
|NB|67,2|41,0|82,6|81,8|
|SVM|64,3|40,7|84,6|79,4|
|BiNB|71,0|41,9|82,7|83,1|
|VecAvg|73,3|32,7|85,1|80,1|
|RNN|79,0|43,2|86,1|82,4|
|MV-RNN|78,7|44,4|86,8|82,9|
|RNTN|80,7|45,7|87,6|85,4|

- **Co oznaczają nagłówkowe liczby:** 85,4% to dokładność binarna na **całych zdaniach** (poprzedni stan wiedzy poniżej 80%), a 80,7% to dokładność 5-klasowa na **wszystkich frazach**, wśród których wiele jest krótkich i neutralnych. Dla całych zdań w 5 klasach najlepszy wynik to tylko 45,7%. Autorzy sami zauważają, że większość krótkich fraz jest neutralna, a silniejszy sentyment pojawia się w dłuższych.
- **Modele bag-of-words** są konkurencyjne na długich frazach, ale gorsze na krótkich, gdzie liczą się negacja i kompozycja (opis Fig. 6, wykresu nie widziałem).
- **"X but Y" (131 zdań):** RNTN 41%, MV-RNN 37%, RNN 36%, BiNB 27%. Kryterium jest ścisłe (poprawne etykiety obu części i węzła nad "but" i Y).
- **Negacja zdań pozytywnych (Tabela 2, 21 zdań):** poprawne odwrócenie sentymentu: RNTN 71,4%, MV-RNN 52,4%, RNN 33,3%, BiNB 19,0%.
- **Negacja zdań negatywnych:** RNTN zwiększa aktywacje pozytywne w 81,8% przypadków (BiNB 27,3%). Autorzy podkreślają, że "not terrible" znaczy "mniej źle", a niekoniecznie "dobrze".
- **Wniosek główny:** tylko model, który uwzględnia strukturę składniową i tensorową interakcję, poprawnie łapie zasięg negacji. Modele bez kolejności słów nie radzą sobie z trudnymi przykładami.

## Ograniczenia

- **Model jest specyficzny:** wymaga drzewa składniowego, a jakość parsera i błędy parsowania nie są w pracy omawiane. Dla nas to bez znaczenia, bo modelu nie używamy, ale wnioski o negacji dotyczą RNTN, a nie np. BiLSTM czy DistilBERT.
- **Brak wariancji i testów istotności:** Tabela 1 podaje pojedyncze liczby, bez ziaren i przedziałów. Na 1821 zdaniach testowych 1 punkt procentowy to ok. 18 zdań, a różnica RNTN vs MV-RNN na korzeniu binarnym (85,4 vs 82,9) to ok. 45 zdań (moje przeliczenie, bez testu).
- **Małe, ręcznie dobrane zbiory analiz negacji:** 21 zdań pozytywnych. Wielkość zbioru zdań negatywnych nie jest podana, a procenty z Tabeli 2 (27,3; 45,5; 54,6; 81,8) są wielokrotnościami 1/11, co sugeruje 11 lub 22 zdania (moje wnioskowanie). Sposób doboru jest pewnie w materiale dodatkowym. Kryterium "wzrost aktywacji pozytywnych" jest też łagodne.
- **Etykiety fraz są oceniane bez kontekstu** i po percepcji czytelnika. Etykieta zdania w SST to więc ocena annotatorów, a nie etykieta z oryginalnego korpusu Pang i Lee (tam etykieta pochodziła z całej recenzji). Wniosek z tekstu (sekcja 3), do potwierdzenia w materiale dodatkowym.
- **Brak informacji o zgodności annotatorów** i o rozkładzie klas po usunięciu neutralnych w tekście głównym. Nie wiadomo więc, jak zbalansowana jest wersja binarna.
- **Niejasne, na czym trenowano baseline'y:** autorzy piszą, że wszystkie modele zyskują po treningu na nowym zbiorze, ale nie opisują wprost zestawu treningowego dla NB, SVM i VecAvg (frazy czy tylko zdania). Porównanie z naszym TF-IDF + regresja logistyczna wymaga więc ostrożności.
- **Jedna domena i język:** krótkie fragmenty recenzji filmowych po angielsku. Autorzy sami wspominają potrzebę krótkich komentarzy (np. Twitter), ale tego nie badają.
- **Niespójności w tekście (do ostrożnego cytowania):**
    - abstrakt i zakończenie mówią o klasyfikacji pojedynczych zdań (85,4%), a sekcja 5.2 o "short phrases" (s. 1638). Liczba 85,4% to kolumna "binarnie, korzeń", czyli całe zdania,
    - czas uczenia: "mniej niż 3 godziny" (sekcja 4.4) vs "3-5 godzin" (sekcja 5),
    - "poprawa o 9,7%" z abstraktu to 9,7 **punktu procentowego** względem BiNB w kolumnie "5 klas, wszystkie węzły" (80,7 - 71,0, moje przeliczenie),
    - praca nie używa nazwy "SST-2", nazwa pochodzi z późniejszych benchmarków.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [x] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Źródło opisu zbioru SST** w dokumentacji (sekcja o danych): skład (zdania z recenzji filmowych, Pang i Lee 2005), procedura etykietowania fraz, podział 8544 / 1101 / 2210 zdań oraz wersja binarna 6920 / 872 / 1821 po usunięciu neutralnych. Cytujemy te podziały jako liczby z pracy, a nie z popularnych kopii zbioru.
- **"SST-2" to wersja binarna z tej pracy.** W popularnych kopiach (GLUE, z pamięci, **do sprawdzenia**) zbiór treningowy składa się z ok. 67 tys. **fraz**, a dev (872) i test (1821) ze zdań, przy czym etykiety testu w GLUE są ukryte. Konsekwencje do zapisania w decyzjach z Etapu 2:
    - jako stały podzbiór testowy do wyjaśnień (500-1000) naturalnie pasuje 872 zdań z dev. Wtedy early stopping i strojenie trzeba robić na wydzielonej części treningu, żeby nie wybierać modelu na tych samych przykładach, które wyjaśniamy,
    - trzeba zdecydować, czy trenujemy na samych zdaniach, czy też na frazach (inny rozkład długości, wpływ na jakość baseline'u TF-IDF i BiLSTM),
    - zapisać, ile przykładów ma klasę neutralną i jak ją odfiltrowano, bo nasz plan zakłada klasyfikację binarną.
- **Liczby z Tabeli 1 jako punkt odniesienia z zastrzeżeniem:** wyniki BoW (SVM 79,4%, NB 81,8%, BiNB 83,1% na korzeniu binarnym) są ciekawe dla porównania z naszym baseline'em TF-IDF + regresja logistyczna, ale tamte modele trenowano inaczej (prawdopodobnie na frazach, patrz Ograniczenia). Nie używamy ich jako celu dla własnych wyników bez zastrzeżenia.
- **Jednostka "słowa" w SST:** drzewa i Fig. 1 oraz 9 pokazują, że tokenizacja parsera oddziela znaki interpunkcyjne ("." i ",") oraz końcówkę "n't" jako osobne liście (wniosek z etykiet w wyciągu z PDF). To przydaje się do ablacji agregacji z podsłów do słów i do wyboru, czy do "k% słów" w comprehensiveness i sufficiency liczymy interpunkcję. Wybór zapisać w dokumentacji.
- **Negacja jako argument do dyskusji o usuwaniu słów (hipoteza, nie wynik pracy):** praca pokazuje, że sentyment frazy nie jest sumą sentymentów słów ("not terrible" nie znaczy "dobre", a zdanie z "but" jest zdominowane przez drugą część). Usunięcie "not" lub "n't" odwraca polaryzację, więc dwie strategie usuwania (usunięcie tokenu vs maska) mogą się tu różnić szczególnie mocno, a wierność mierzona addytywnie może być zawodna. Jeśli zdecydujemy się na analizę podzbioru zdań z negacją, praca daje ku temu uzasadnienie lingwistyczne, ale to nasz pomysł do rozważenia, a nie decyzja.
- **Możliwy dodatek "zgodność z ludzkimi adnotacjami" dla sentymentu:** SST ma etykiety pojedynczych słów, więc teoretycznie można sprawdzać, czy znak i wielkość atrybucji pokrywają się z polaryzacją słów. Ostrożnie: większość krótkich fraz jest neutralna (sparse sygnał), etykiety są oceniane bez kontekstu, a to miara zgodności z człowiekiem, a nie wierności (rozróżnienie jak w notatce o Atanasovej i in.). Nasz plan wskazuje e-SNLI jako główną opcję dodatku, więc to tylko alternatywa, jeśli e-SNLI nie zadziała.
- **Tło do stanu wiedzy:** SST jest jednym z najczęściej używanych zbiorów do oceny wyjaśnień w sentymencie (Jain i Wallace używają SST, z pamięci, **do sprawdzenia** w ich notatce). Sama praca Socher i in. nie dotyczy wyjaśnialności.
- Metody ani metryki stąd nie bierzemy. Model RNTN nie wchodzi w zakres projektu.

## Cytaty (krótkie, ze stronami)

- "the first corpus with fully labeled parse trees" (s. 1631)

Parafrazy do wykorzystania z numerami stron (bez cudzysłowu): większość krótkich fraz jest neutralna, a silniejszy sentyment narasta w dłuższych (s. 1633); modele ignorujące kolejność słów nie radzą sobie z trudnymi przykładami negacji (s. 1633); modele rekurencyjne bez nieliniowości tracą ponad 5% dokładności (s. 1637).

## Pytania i wątpliwości

- Jak dokładnie powstaje etykieta binarna: jaki próg na skali sentymentu i jak łączy się trzy oceny? Odpowiedź jest pewnie w materiale dodatkowym (nie widziałem) lub w dokumentacji wydania zbioru.
- Jaki jest rozkład klas w wersji binarnej (6920 / 872 / 1821)? Do policzenia na naszych danych, przy okazji stratyfikacji podzbioru testowego.
- Czy w używanej kopii SST (GLUE lub inna) trening to frazy czy zdania, i czy test z etykietami jest dostępny? Do sprawdzenia przy przygotowaniu danych w Etapie 2.
- Jakie są średnia i rozkład długości zdań w wordpiece'ach DistilBERT i w słowach parsera? Praca podaje tylko statystykę n-gramów, a od długości zależy sens "k% słów" przy k = 1, 5, 10 (przy bardzo krótkich zdaniach 1% to mniej niż jedno słowo).
- Czy zdania z negacją i "but" wypadają gorzej pod względem wierności wyjaśnień? Pytanie otwarte, możliwy podział przykładów w Etapie 4 (do rozważenia razem z podziałem na łatwe i trudne).
- Do przeczytania: Pang i Lee 2005 (źródło zdań i etykiet oryginalnych), materiał dodatkowy do Socher i in. (zbieranie danych, zgodność annotatorów), opis SST-2 w GLUE (Wang i in. 2018, z pamięci, **do potwierdzenia**).
- Grupa "dane" ma teraz dwie notatki (SNLI i SST), więc akapit syntezy warto pisać po przeczytaniu prac o artefaktach w NLI (Gururangan, Poliak). Samo zestawienie obu zbiorów byłoby opisem, a nie argumentem.