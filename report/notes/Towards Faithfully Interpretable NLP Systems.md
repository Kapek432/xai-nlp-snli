# [Jacovi i Goldberg, 2020] Towards Faithfully Interpretable NLP Systems: How should we define and evaluate faithfulness?

**Link:** https://arxiv.org/abs/2004.03685 (PDF: https://arxiv.org/pdf/2004.03685), ACL 2020 (informacja z pamięci, w pobranym tekście brak danych o konferencji, do potwierdzenia)  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (cały tekst główny oraz bibliografia). Praca jest krótka, bez rysunków i tabel z wynikami. Pobrany tekst nie miał numeracji stron, więc cytat podaję z numerem sekcji.  
**Grupa tematyczna:** ocena wyjaśnień (definicja i ocena wierności, praca stanowiskowa, _opinion piece_)

---

## Problem i teza

Praca stanowiskowa, bez własnych eksperymentów. Autorzy uważają, że w badaniach nad interpretowalnością NLP miesza się różne kryteria jakości wyjaśnienia, a dla wierności (_faithfulness_) nie ma spójnej, formalnej definicji. Twierdzą dwie rzeczy: (1) wierność i wiarygodność (_plausibility_) trzeba wyraźnie rozdzielić i oceniać wierność bez udziału człowieka, (2) wierność jest zwykle traktowana binarnie ("wierna albo nie"), co stawia nierealistycznie wysoką poprzeczkę, więc należy przejść na skalę stopniowaną (_grayscale_).

## Metoda

Przegląd literatury i argumentacja, bez eksperymentów.

- **Rozróżnienie (sekcja 2):** wiarygodność to to, jak przekonujące jest wyjaśnienie dla człowieka. Wierność to to, jak dokładnie odzwierciedla ono rzeczywisty proces rozumowania modelu. Jedno może zachodzić bez drugiego (przykład: generator wyjaśnień tekstowych uczony na ludzkich uzasadnieniach daje wysoką wiarygodność bez żadnej gwarancji wierności). Najgorszy przypadek to wyjaśnienie wiarygodne, ale niewierne, szczególnie tam, gdzie decyzje mają skutki prawne (przykład z predykcją recydywy).
- **"Inherently interpretable" (sekcja 3):** to tylko twierdzenie do zweryfikowania. Attention było uważane za wewnętrznie interpretowalne, a późniejsze prace podają jego wierność w wątpliwość.
- **Ocena przez użyteczność (sekcja 4):** wynik użytkownika w zadaniu (podejście HCI/IUI) nie mówi nic o wierności, bo pokazuje tylko korelację między wiarygodnością wyjaśnień a poprawnością modelu. Autorzy podają skrajny przykład fikcyjnego systemu, który przy poprawnej predykcji pokazuje losowe słowa treściowe, a przy błędnej losową interpunkcję. Taki system poprawia wyniki użytkownika, a nie ma z modelem nic wspólnego.
- **Wytyczne (sekcja 5), w skrócie:**
    1. jawnie mówić, czy ocenia się wierność, czy wiarygodność,
    2. nie używać ludzkiej oceny jakości wyjaśnienia do oceny wierności (człowiek nie potrafi ocenić wierności, bo gdyby rozumiał model, wyjaśnienie byłoby zbędne),
    3. nie używać ludzkich etykiet wzorcowych (_gold labels_), bo wprowadzają ludzkie założenia o tym, co model _powinien_ robić, i przesuwają ocenę w stronę wiarygodności,
    4. nie wierzyć w "wewnętrzną interpretowalność" bez weryfikacji, te same testy co dla metod post-hoc,
    5. nie opierać oceny wierności systemów IUI na wynikach użytkownika.
- **Trzy założenia, na których opierają się obecne testy wierności (sekcja 6):**
    - **Model Assumption:** dwa modele dają te same predykcje wtedy i tylko wtedy, gdy mają to samo rozumowanie. Wniosek 1.1: metoda jest niewierna, jeśli daje różne wyjaśnienia dla modeli o tych samych decyzjach (dowód przez kontrprzykład, np. adversarial training u Wiegreffe i Pinter). Wniosek 1.2: wyjaśnienie jest niewierne, jeśli daje inne decyzje niż model (to fidelity, gdy wyjaśnienie samo jest modelem, oraz _forward simulation_, gdy ludzie symulują decyzję modelu na podstawie wyjaśnienia).
    - **Prediction Assumption:** dla podobnych wejść model podejmuje podobne decyzje wtedy i tylko wtedy, gdy rozumuje podobnie. Wniosek: niewierne jest wyjaśnienie, które różni się dla podobnych wejść i wyjść. Służy głównie do obalania wierności. Tu mieszczą się testy odporności/stabilności (Alvarez-Melis i Jaakkola, Kindermans i in.) oraz argument Jain i Wallace dla attention. Autorzy zaznaczają, że testy odporności są trudne w NLP z powodu dyskretnego wejścia.
    - **Linearity Assumption:** pewne części wejścia są ważniejsze od innych, a ich wkłady są niezależne. Wniosek: w pewnych warunkach mapy cieplne (heat-maps, atrybucja cech) mogą być wierne. Z tego założenia wynikają testy erasure (usuwanie najważniejszych lub najmniej ważnych elementów), w tym comprehensiveness i sufficiency (Yu i in. 2019, DeYoung i in. 2019), czyli formalne uogólnienie erasure. Autorzy w przypisie zaznaczają, że tego założenia nie popierają, tylko opisują, że jest używane.
- **Czy wierność jest w ogóle osiągalna (sekcje 7-8):** wyjaśnienie jest przybliżeniem rozumowania modelu, więc z definicji traci informację i zawsze da się znaleźć kontrprzykład (argument z zasady szufladkowej). Dowodzenie niewierności przez kontrprzykład jest więc nieproduktywne. Propozycja: formalna, stopniowana miara, która pozwala powiedzieć, że metoda jest "wystarczająco wierna, by być użyteczną". Dwa kierunki: (1) stopień wierności dla konkretnych modeli i zadań (np. może być niewierna dla pewnego QA, a wierna dla sentymentu filmowego), (2) stopień wierności dla podobszarów przestrzeni wejść (sąsiedztwa podobnych wejść lub pojedyncze instancje). Konkretna formalizacja jest pozostawiona społeczności jako wyzwanie.

## Dane i konfiguracja eksperymentów

Nie dotyczy (praca stanowiskowa). Wszystkie odniesienia do wyników pochodzą z cytowanych prac (Jain i Wallace, Wiegreffe i Pinter, Serrano i Smith, Kindermans i in., Feng i in., DeYoung i in. i inne). Oryginałów nie sprawdzałem, więc traktuję je jako opis autorów.

## Wyniki i wnioski

Wnioski stanowiskowe, nie empiryczne:

- Wierność i wiarygodność trzeba oceniać osobno, a wierność bez nadzoru człowieka i bez ludzkich etykiet.
- Obecne definicje wierności da się sprowadzić do trzech założeń (model, predykcja, liniowość), z których każde jest użyteczne głównie do obalania, a nie dowodzenia wierności.
- Binarna wierność jest praktycznie nieosiągalna. Potrzebna jest skala stopniowana, zależna od modelu, zadania i fragmentu przestrzeni wejść.
- Wynik nie wynika z danych, tylko z argumentacji i uporządkowania literatury.

## Ograniczenia

- **Brak własnych danych:** teza o nierealistyczności binarnej wierności opiera się na argumencie koncepcyjnym (przybliżenie traci informację) i na trendzie w literaturze, a nie na pomiarze.
- **Brak formalizacji miary stopniowanej:** autorzy sami zostawiają ją jako wyzwanie. Nie ma więc gotowej metryki do zastosowania.
- **Definicja "wierności" jest uporządkowaniem istniejących praktyk, nie rozstrzygnięciem:** autorzy odkładają dyskusję o słuszności trzech założeń na później (a Linearity Assumption wprost przyznają, że nie popierają).
- **Nie omawia konkretnych słabości erasure:** w tej pracy nie ma wprost zastrzeżenia o wejściach spoza rozkładu (OOD) po usunięciu słów. Pojawia się ono w innych notatkach (Hooker i in., przytoczone w notatce o Bastings i Filippova), więc nie przypisywać go tej pracy.
- **Zastrzeżenie o testach odporności w NLP** (dyskretne wejście) jest podane bez rozwinięcia i bez propozycji rozwiązania.
- Krytyka wobec tej pracy: w pobranym tekście nie ma, nie sprawdzałem jej w literaturze.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Uzasadnienie wyboru rdzenia oceny:** nasz plan opiera się na wierności względem modelu (comprehensiveness i sufficiency według ERASER). Ta praca daje ramę do opisania, co te metryki faktycznie zakładają: są testami erasure, czyli wynikają z Linearity Assumption (niezależne wkłady cech). W sekcji metodologii warto to napisać wprost i podać jako ograniczenie: metryki nie dowodzą wierności, tylko "testują obietnicę" mapy cieplnej. Autorzy sami nie popierają tego założenia, więc nie przedstawiać go jako pewnika.
- **e-SNLI to wiarygodność, nie wierność:** według wytycznych 2 i 3 porównanie z ludzkimi podświetleniami (precision@k) mierzy zgodność z ludzkimi priorami, a nie wierność. W dokumentacji trzeba to opisać jako ocenę wiarygodności (_plausibility_), osobną od wierności. Spójne z rozróżnieniem _faithful_ vs _plausible_ z notatek o Wiegreffe i Pinter oraz Bastings i Filippova. Wynika stąd też, że w tabelach wyników e-SNLI nie powinno się mieszać z krzywymi wierności.
- **Stabilność to Prediction Assumption:** nasz dodatkowy wymiar (korelacja rang przy drobnych zmianach tekstu, zmienność LIME/SHAP między uruchomieniami) odpowiada trzeciej części tej ramy. Zastrzeżenie autorów, że odporność jest w NLP trudna przez dyskretne wejście, warto przywołać przy opisie perturbacji (np. jak dobieramy "podobne" wejścia). To zapis ograniczenia, nie gotowa metoda.
- **Baseline TF-IDF + regresja logistyczna:** sekcja 3 (wewnętrzna interpretowalność jest twierdzeniem) sugeruje, żeby wagi baseline'u nie traktować jako "prawdy", tylko też ocenić tymi samymi metrykami wierności co pozostałe metody. W planie wagi pełnią rolę punktu odniesienia, więc to propozycja do rozważenia, nie decyzja.
- **Wynik stopniowany zamiast "metoda działa albo nie":** raportować wierność osobno dla każdego modelu i zadania (SST-2 i SNLI) oraz jej rozrzut między instancjami (kierunek 2 z sekcji 8, na poziomie instancji), a nie jedną liczbę zbiorczą. Wniosek końcowy projektu ("która metoda dla którego modelu i zadania") jest dokładnie kierunkiem 1 z sekcji 8. To zgodne z planem Etapu 3, ale przy formułowaniu wniosków unikać słów "wierna/niewierna" w sensie absolutnym.
- **Zdanie o attention:** sekcja 3 zbiera spór wokół attention (Serrano i Smith, Jain i Wallace, Wiegreffe i Pinter) jako przykład, że "wewnętrznie interpretowalne" nie znaczy "wierne". Pasuje do akapitu o attention rollout (nie traktujemy go jako gotowego wyjaśnienia).
- **Do akapitu syntezy** (grupa "attention / ocena wyjaśnień"): [Jacovi i Goldberg, 2020] porządkują spór, wskazując, że prace Jain i Wallace oraz Wiegreffe i Pinter odwołują się do różnych założeń (Prediction Assumption vs Model Assumption), więc część różnicy wynika z definicji wierności, a nie z samych wyników. To mój wniosek z porównania opisów w tej pracy, który warto potwierdzić po przeczytaniu Wiegreffe i Pinter.

## Cytaty (krótkie, ze stronami)

- "strictly faithful interpretation is a 'unicorn'" (sekcja 9, numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Jak w praktyce zdefiniować "wystarczającą wierność" w naszym projekcie? Praca zostawia to jako wyzwanie. Minimalny kandydat: porównanie z losowymi ważnościami i raportowanie rozrzutu między instancjami. Wymaga decyzji i zapisania.
- Czy testy erasure (nasze metryki) da się uzupełnić o test oparty na Model Assumption (np. porównanie wyjaśnień dla dwóch modeli o podobnych predykcjach, np. LSTM i DistilBERT)? Hipoteza do sprawdzenia, poza podstawowym zakresem.
- Czy w naszym zadaniu NLI (para zdań) założenie niezależnych wkładów cech jest szczególnie wątpliwe (wkład słowa w hipotezie zależy od premisy)? To moja hipoteza, praca tego nie rozstrzyga.
- Do przeczytania: Wiegreffe i Pinter 2019, Serrano i Smith 2019, DeYoung i in. 2019 (ERASER, definicje comprehensiveness i sufficiency), Hooker i in. 2019 (usuwanie a OOD), Kindermans i in. 2019, Alvarez-Melis i Jaakkola 2018 (odporność).
- Zweryfikować: dane konferencji (ACL 2020), numer strony cytatu.