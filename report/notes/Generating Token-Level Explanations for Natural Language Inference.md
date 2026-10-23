# [Thorne i in., 2019] Generating Token-Level Explanations for Natural Language Inference

**Link:** https://arxiv.org/abs/1904.10717 (PDF: https://arxiv.org/pdf/1904.10717), NAACL 2019 (informacja z pamięci, w pobranym tekście brak danych o konferencji, do potwierdzenia)  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (cały tekst główny, tabela 1 i bibliografia). Rysunek 1 (przykład z e-SNLI) znam tylko z podpisu i przykładu w tekście. Praca nie ma dodatków.  
**Grupa tematyczna:** ocena wyjaśnień / metoda (NLI, zgodność z ludzkimi adnotacjami; powiązanie z grupą attention)

---

## Problem i teza

Autorzy zauważają, że wyjaśnianie klasyfikatorów dla pojedynczego tekstu jest dobrze zbadane, a dla klasyfikatorów par zdań (NLI) nie było takich prób. Pytają, czy da się wygenerować wyjaśnienia na poziomie tokenów (które słowa premisy i hipotezy uzasadniają relację) **bez danych treningowych z adnotacją takich wyjaśnień**, i jak wypadają tu metody black-box (LIME, Anchors) wobec metody white-box opartej na progowaniu attention z regularyzacją MIL. Wniosek: LIME daje wyjaśnienia najbliższe ludzkim, ale jest o rzędy wielkości wolniejszy. Regularyzacja przybliża attention do ludzkich adnotacji, ale nie dorównuje metodom black-box, zwłaszcza dla premisy. Oceniają **zgodność z człowiekiem**, a nie wierność modelowi.

## Metoda

- **Model (sekcja 2):** zamrożone embeddingi GloVe -> wspólny LSTM osobno dla premisy i hipotezy (niezależne kodowanie zdań) -> macierz attention między tokenami premisy i hipotezy (projekcja `f_attend`, iloczyn skalarny, normalizacja liniowa L1, nie softmax) -> klasyfikator `f_cls` na uwagowych stanach końcowych obu zdań. Dokładność ok. 81% (podana dla modelu z progowanym attention).
- **Wyjaśnienie z attention (sekcja 3):** tokeny, dla których tanh(a) ≥ τ (próg τ). Wartość τ nie jest podana w tekście.
- **MIL (3.1):** trzy regularyzatory dodane do straty, zaadaptowane z Rei i Søgaard 2018 (zero-shot tagging):
    - R1: entropia rozkładów attention (kara za rozkłady równomierne, czyli zachęta do rzadkości),
    - R2: wymaga, żeby w każdym zdaniu przynajmniej jeden token miał wagę bliską 1. Wyjątek zgodny z e-SNLI: dla klasy neutralnej nie wybieramy żadnych tokenów z premisy,
    - R3: kara za najmniejszą wagę, więc przynajmniej jeden token ma wagę bliską 0 (nie wszystko jest wyjaśnieniem).
- **Black-box (4.1):** LIME i Anchors z kodu autorów oryginałów, hiperparametry domyślne. **Adaptacja do NLI: analiza uruchamiana dwa razy, osobno dla premisy i dla hipotezy** (perturbacje tylko w jednym zdaniu naraz, drugie stałe). LIME: model zastępczy trenowany na perturbacjach przez usuwanie tokenów. Anchors: reguła (zbiór tokenów) utrzymująca predykcję przy podstawianiu słów.
- **Baseline nadzorowany (4.2):** ten sam model z dekoderem LSTM-CRF, trenowany łącznie na klasyfikacji i tagowaniu tokenów z e-SNLI (górna granica tego, co daje bezpośredni nadzór).

## Dane i konfiguracja eksperymentów

- **SNLI + e-SNLI** (Camburu i in. 2018): ludzkie podświetlenia słów kluczowych dla relacji. Przy wielu adnotacjach bierze się **sumę** zbiorów. Dev do doboru hiperparametrów, wyniki na teście.
- **Metryka:** token-level precision, recall i F1 względem ludzkich podświetleń, osobno dla premisy i hipotezy. Do tego czas na instancję (1 wątek, AWS c4.xlarge).
- **Punkt odniesienia:** wybranie wszystkich tokenów daje precision 18,5% dla premisy i 35,2% dla hipotezy.
- Implementacja w AllenNLP, Adagrad, LSTM 200. Modele z MIL wybierano wg wysokiego F1 hipotezy na dev, bez dużej straty trafności.

## Wyniki i wnioski

Tabela 1 (F1, %, premisa / hipoteza; czas na instancję):

|Metoda|Premisa F1|Hipoteza F1|Czas (s)|
|---|---|---|---|
|Nadzorowany LSTM-CRF|55,70|65,41|0,02|
|Progowane attention (liniowe)|19,56|39,89|0,01|
|+ MIL (R1+R2+R3)|22,18|57,78|0,01 (tabela podaje „-", czas przypisany modelowi attention)|
|LIME|53,72|61,58|64|
|Anchors|27,14|58,03|10|

- **MIL pomaga głównie dla hipotezy:** względem progowanego attention precision rośnie o 6,68 pkt proc., a recall o 28,05 pkt proc. (F1 z 39,89 do 57,78). Dla premisy poprawa jest mała (F1 z 19,56 do 22,18).
- **Pełny komplet R1+R2+R3 wypada najlepiej**, ale dla premisy sam R1 pogarsza F1 (16,12), więc regularyzatory nie działają addytywnie wszędzie.
- **LIME najlepszy wśród metod bez nadzoru tokenowego, szczególnie dla premisy** (F1 53,72 vs 27,14 Anchors i ok. 22 attention). Dla hipotezy różnice są małe (LIME 61,58, Anchors 58,03, MIL 57,78).
- **Czas:** metody black-box ok. trzy rzędy wielkości wolniejsze (0,01 s vs 64 s dla LIME). To argument praktyczny za metodami wbudowanymi w model.
- **Attention słabo zgadza się z miarami ważności**, co autorzy łączą z równoległą pracą Jain i Wallace 2019.
- **Anchors zachowują się inaczej niż LIME na tym samym modelu** (niski recall dla premisy, bliższe temu, na co model „patrzy"), czyli metody black-box nie są wymienne.
- **Baseline nadzorowany:** wysoka precyzja, niski recall. Uczy się przewidywać częste słowa z podświetleń (man, woman, dog, people), a nie słowa specyficzne dla instancji. Autorzy wiążą to ze sposobem budowy SNLI (jedna premisa -> trzy hipotezy, w ok. 60% z 250 przejrzanych par fraza podmiotowa była całkiem lub częściowo wspólna). Te słowa nie pokrywały się z cechami silnie skorelowanymi z etykietą (Poliak i in., Gururangan i in.).

## Ograniczenia

- **Mierzą zgodność z człowiekiem, nie wierność modelowi.** F1 względem e-SNLI mówi, czy wyjaśnienie wygląda jak ludzkie (_plausibility_), a nie czy odzwierciedla decyzję modelu (_faithfulness_). Sami zaznaczają we wstępie, że to dwie różne rzeczy, ale w eksperymentach mierzą tylko pierwszą. LIME „wygrywa" na osi zgodności z człowiekiem, co nie znaczy, że jest wierniejszy. W naszych terminach (Wiegreffe i Pinter) to wynik na osi wiarygodności, nie wierności.
- **Jeden model, jedna architektura:** LSTM z niezależnym kodowaniem zdań i cross-attention, GloVe zamrożone. Brak transformerów, CNN i modeli sklejających parę w jedną sekwencję. Autorzy twierdzą, że metody dają się zastosować do „bardziej złożonych architektur tej samej rodziny", ale tego nie testują.
- **Rozmiar wyjaśnienia nie jest kontrolowany w sposób opisany w tekście.** F1 zależy od liczby wybranych tokenów, a dla LIME i Anchors nie ma w tekście informacji, ile tokenów trafia do wyjaśnienia (domyślne ustawienia kodu). Dla attention jest próg τ (wartość nieznana). Porównanie metod przy innej liczbie wybranych słów może być niesprawiedliwe. Dla porównania przy stałym k pasuje precision@k.
- **„Bez nadzoru" ma zastrzeżenie:** etykiety tokenowe nie wchodzą do treningu, ale dev z e-SNLI służy do wyboru hiperparametrów i modelu (wg F1 hipotezy), więc jest pośredni wpływ ludzkich adnotacji.
- **Brak powtórzeń z różnymi ziarnami i testów istotności.** Nie wiem, jak stabilne są różnice rzędu 1-4 pkt F1 (np. MIL vs Anchors dla hipotezy: 57,78 vs 58,03).
- **Premisa pozostaje otwartym problemem:** autorzy przyznają, że attention nie daje satysfakcjonujących wyjaśnień dla premisy. Proponują wyjaśnienie (niezależne kodowanie, a w NLI liczą się porównania par tokenów między zdaniami), ale to hipoteza, nie wynik.
- **Tylko analiza osobno dla premisy i hipotezy** w metodach black-box. Nie badają perturbacji obu zdań naraz ani interakcji między nimi.
- **Czas mierzony na jednym wątku** na jednej maszynie, więc wartości bezwzględne nie przenoszą się na nasze GPU, ale rząd wielkości różnicy jest informatywny.
- **Zakres:** praca z 2019 r., bez IG, SHAP i attention rollout.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Precedens dla dodatku „zgodność z e-SNLI":** to praca, która robi dokładnie ten pomiar (token-level P/R/F1 względem podświetleń e-SNLI, osobno dla premisy i hipotezy, suma wielu adnotacji). Można się na nią powołać przy opisie metryki zgodności z człowiekiem. Nasz plan przewiduje precision@k, które omija problem nieznanej wielkości wyjaśnienia (zob. ograniczenia). Zapisać obie wersje do rozważenia i wybrać jedną.
- **Decyzja o parze zdań (plan, Etap 2: „zdecydujcie, jak obsłużyć parę zdań"):** praca daje gotowy wariant „analiza osobno dla premisy i hipotezy" (LIME dwa razy). Warto w dokumentacji opisać wybór jako decyzję metodologiczną i wskazać, że ma konsekwencje: wyniki dla premisy i hipotezy zgłaszamy osobno, bo ich jakość się wyraźnie różni (tu LIME 53,72 vs 61,58). To obserwacja z jednej pracy i jednego modelu, nie reguła.
- **Baseline'y odniesienia:** „wybierz wszystkie tokeny" (precision 18,5% / 35,2%) to odpowiednik naszego losowego baseline'u dla zgodności z e-SNLI. Przy raportowaniu precision@k warto podać też, ile wynosi wartość przy losowych ważnościach.
- **Obsługa klasy neutralnej:** w e-SNLI dla klasy neutralnej nie ma podświetleń premisy (praca stosuje tę regułę w R2). Przy liczeniu zgodności dla premisy trzeba to uwzględnić (np. wyłączyć neutralne przykłady z metryki premisy), inaczej wyniki będą zniekształcone. Informację biorę z opisu R2 w tej pracy. **Do zweryfikowania w opisie e-SNLI (Camburu i in.).**
- **Nadzorowany baseline jako ostrzeżenie:** model nadzorowany uczy się częstych słów („man", „dog"), co daje wysoką precyzję bez wyjaśniania instancji. Wniosek na przyszłość: wysoka zgodność z ludzkimi adnotacjami może wynikać z artefaktów zbioru (wspólna fraza podmiotowa w premisie i hipotezie, ok. 60% w próbce 250 par), a nie z jakości wyjaśnienia. To pasuje do uwagi z notatki o Madsen i in. o heurystykach z HANS (nakładanie się słów). W dyskusji wyników zgodności z e-SNLI jako możliwe wyjaśnienie, nie jako ustalenie.
- **Argument do dyskusji o attention (grupa attention):** niezależny wynik w NLI, zgodny z Jain i Wallace: progowane attention wypada gorzej niż LIME pod względem zgodności z człowiekiem. Zastrzeżenia: to LSTM z cross-attention, a nie transformer, a oś oceny jest inna niż u J&W (zgodność z człowiekiem, nie z gradientami i LOO). Nie wolno z tego wnioskować, że rollout w DistilBERT wypadnie podobnie, to hipoteza do sprawdzenia na naszych danych.
- **Koszt obliczeniowy LIME:** liczby (64 s vs 0,01 s na instancję) potwierdzają zasadność planu, że SHAP i LIME liczymy na stałym, niewielkim podzbiorze. Nasze czasy zmierzymy sami (inny sprzęt i model), ta praca daje tylko rząd wielkości.
- **Ewentualny dopisek do akapitu syntezy** (grupa „attention", szablon z Szablonu notatki): [Thorne i in., 2019] pokazują w NLI (e-SNLI, LSTM), że progowane attention ma znacznie niższą zgodność z ludzkimi podświetleniami niż LIME (zwłaszcza dla premisy), a regularyzacja MIL poprawia to głównie dla hipotezy. Zgadza się to z wnioskiem [Jain i Wallace, 2019], ale dotyczy innej osi oceny (zgodność z człowiekiem, nie wierność), więc nie rozstrzyga sporu o wierność.

## Cytaty (krótkie, ze stronami)

- "orders of magnitude faster" (abstrakt, o metodzie opartej na attention; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Ile tokenów trafia do wyjaśnienia LIME i Anchors w tej pracy i jaki jest próg τ dla attention? Z tekstu tego nie wynika, więc porównanie F1 jest trudne do odtworzenia. Sprawdzić w kodzie autorów (jeśli dostępny) albo przyjąć, że u nas stałe k rozwiązuje ten problem.
- Czy ranking metod pod względem zgodności z e-SNLI (LIME > Anchors ≈ MIL > attention) pokryje się z rankingiem wierności z ERASER na tym samym modelu? To pytanie badawcze z planu (opcjonalny dodatek), praca na nie nie odpowiada.
- Czy zgodność z e-SNLI dla DistilBERT (sklejona para zdań) będzie wyższa niż dla LSTM z niezależnym kodowaniem? Autorzy tłumaczą słabe wyniki premisy właśnie niezależnym kodowaniem. Hipoteza do sprawdzenia, nie założenie.
- Jak potraktować przykłady neutralne przy liczeniu zgodności dla premisy? (zob. wyżej, do zweryfikowania w e-SNLI).
- Do przeczytania: Camburu i in. 2018 (e-SNLI, definicja adnotacji i podświetleń), Rei i Søgaard 2018 (źródło regularyzatorów MIL), Poliak i in. 2018 oraz Gururangan i in. 2018 (artefakty adnotacji w SNLI, ważne przy interpretacji zgodności), Nguyen 2018 (porównanie ewaluacji automatycznej i ludzkiej wyjaśnień lokalnych).
- Zweryfikować: dane konferencji (NAACL 2019), numer strony cytatu.