# [McCoy, Pavlick i Linzen, 2019] Right for the Wrong Reasons: Diagnosing Syntactic Heuristics in Natural Language Inference

**Link:** https://aclanthology.org/P19-1334 (PDF: https://aclanthology.org/P19-1334.pdf), ACL 2019 (Florence, s. 3428-3448; dane z nagłówka pobranego PDF)  
**Data czytania:** 2026-10-11  
**Status:** przeczytany dokładnie (tekst główny, bibliografia i dodatki A-F, w tym tabele 4-14). Rysunków (Fig. 1-3) nie widziałem, bo w pobranym tekście są tylko podpisy i osie, więc wnioski o nich opieram na podpisach i opisie w tekście.  
**Grupa tematyczna:** dane (artefakty i heurystyki w NLI, zbiór diagnostyczny)

---

## Problem i teza

Model może mieć wysoką trafność na zbiorze testowym z tego samego rozkładu co trening, opierając się na heurystykach, które działają dla częstych przykładów, a zawodzą w trudniejszych. Autorzy badają to w NLI i stawiają hipotezę, że modele statystyczne uczą się trzech zawodnych heurystyk składniowych: (i) **lexical overlap** (przesłanka implikuje każdą hipotezę zbudowaną ze słów przesłanki), (ii) **subsequence** (przesłanka implikuje każdy swój spójny podciąg), (iii) **constituent** (przesłanka implikuje każde swoje pełne poddrzewo w drzewie składniowym). Heurystyki tworzą hierarchię (constituent jest przypadkiem szczególnym subsequence, a ten lexical overlap). Żeby sprawdzić, czy modele je przyjęły, budują kontrolowany zbiór **HANS**, w którym heurystyki prowadzą do błędnych etykiet. Teza: modele wytrenowane na MNLI, w tym BERT, zachowują się zgodnie z tymi heurystykami, więc wysoka trafność na zbiorach NLI nie dowodzi rozumienia.

## Metoda

To praca o danych i diagnostyce, więc "metoda" to **konstrukcja zbioru testowego** i protokół oceny.

- **Szablony:** dla każdej z 3 heurystyk po 5 szablonów przykładów zgodnych z heurystyką (etykieta entailment) i 5 przykładów z nią sprzecznych (non-entailment), razem 30 podprzypadków. Z każdego szablonu wygenerowano 1000 przykładów, czyli 10 000 na heurystykę. Przykłady jednej heurystyki nie wpadają w węższą (np. hipoteza w przypadkach lexical overlap nie jest podciągiem ani składnikiem przesłanki).
- **Kontrola wiarygodności:** słownik rdzeniowy z Ettinger i in. (2018), w którym każdy rzeczownik pasuje jako podmiot lub dopełnienie każdego czasownika, żeby uniknąć rozwiązywania przez prawdopodobieństwo semantyczne hipotezy (np. nie generują "the book read the student"). Rozszerzenia słownika dobierane ręcznie.
- **Kontrola dostępności ram czasownikowych:** czasowniki wybierano tak, żeby występowały w MNLI co najmniej 50 razy we wszystkich potrzebnych ramach.
- **Etykiety:** tylko dwie, entailment i non-entailment, bo rozróżnienie neutral vs contradiction było dla tych przykładów niejasne (autorzy podają przykład z biernym "helped by"). Ocena: najwyższy wynik spośród 3 etykiet MNLI, a contradiction i neutral mapowane na non-entailment. Alternatywa (sumowanie prawdopodobieństw) dała mało różnic, bo modele prawie zawsze przypisują ponad 50% jednej etykiecie. Dodatek D pokazuje też trening ze scalonymi etykietami, z podobnymi wynikami.
- **Uzasadnienie oczekiwania, że modele przyjmą heurystyki:** w MNLI przypadków wspierających heurystykę jest znacznie więcej niż przeczących (lexical overlap 2158 vs 261, subsequence 1274 vs 72, constituent 1004 vs 58). Do tego 133 z 261 przypadków przeczących lexical overlap zawiera negację w przesłance bez negacji w hipotezie, więc model może je wyjaśnić inną heurystyką (negacja daje contradiction), zamiast odrzucić overlap.
- **Eksperyment z augmentacją:** MNLI plus 30 000 przykładów w strukturze HANS (ok. 8% z 392 702 przykładów treningowych MNLI), bez przykładów obecnych w HANS. Wariant z wyłączaniem podprzypadków (5 eksperymentów po 6 z 30 podprzypadków) mierzy transfer.

## Dane i konfiguracja eksperymentów

- **Modele (wszystkie trenowane na MNLI):** DA (bag-of-words, Parikh i in. 2016), ESIM (sekwencyjny BiLSTM, Chen i in. 2017), SPINN (oparty na drzewie, wariant PI-NT z podanym parsem, Bowman i in. 2016) oraz BERT (bert-base-uncased, dostrojony na MNLI). DA i ESIM z AllenNLP, SPINN i BERT z kodu autorów.
- **Zbiory:** MNLI (trening i test), HANS, a do transferu zewnętrznego comp_same_short i comp_same_long z Dasgupta i in. (2018), czyli lexical overlap w konstrukcjach porównawczych.
- **Metryka:** trafność na każdym z 6 podzbiorów HANS (3 heurystyki x entailment / non-entailment). Poziom losowy 50%.
- **Ocena ludzka:** podzbiór HANS (114 kategorii po 20 przykładów, po 5 osądów na przykład) oceniany przez 95 uczestników MTurk po odrzuceniu 105 niezaliczających kontroli, oraz 3 ekspertów-lingwistów.
- W tekście nie ma informacji o powtórzeniach treningu z różnymi ziarnami ani o przedziałach ufności dla wyników modeli.

## Wyniki i wnioski

- **MNLI vs HANS:** wszystkie cztery modele mają wysokie wyniki na teście MNLI, a na HANS prawie zawsze przewidują entailment. Trafność w przypadkach entailment bliska 100% (dodatek, tab. 7: najczęściej 0,95-1,00, z niższymi wartościami m.in. BERT 0,77 dla conjunctions w lexical overlap i SPINN 0,84 dla understood argument), a w przypadkach non-entailment poniżej 10% w większości komórek (tab. 8), przy poziomie losowym 50%. Autorzy czytają to jako zachowanie zgodne z użyciem heurystyk.
- **Różnice między modelami:** DA i ESIM bliskie zera we wszystkich heurystykach (nie odróżniają trzech heurystyk, traktują je jak jedno zjawisko lexical overlap). SPINN najlepszy na subsequence i lepszy niż DA i ESIM na constituent, co autorzy łączą z reprezentacją drzewiastą. BERT wyraźnie najlepszy na lexical overlap i constituent, ale dalej daleko poniżej losowego poziomu. Przykłady z dodatku: BERT 0,39 na conjunctions i 0,25 na PP w lexical overlap, ale 0,00 na subject-object swap i na passives, oraz 0,50 dla "embedded under preposition" w constituent, a 0,00 dla "outside embedded clause".
- **Architektura czy dane?** SPINN radzi sobie lepiej niż ESIM i DA na tych samych danych, więc MNLI zawiera jakiś sygnał przeciw heurystykom, ale tylko model z odpowiednim biasem struktury potrafi go użyć. Zarazem autorzy sądzą, że niepowodzenie wynika w dużej części z niewystarczającego sygnału w MNLI: BERT ma dostęp do informacji składniowej (Goldberg 2019), a mimo to ma 0% na zamianie podmiot-dopełnienie. Zastrzegają, że porównanie BERT z resztą jest zaburzone przez wstępny pretraining na dużo większych danych.
- **Czy HANS nie jest zbyt trudny?** Ludzie na MTurk: średnio 76% (w tym 75% dla entailment i 77% dla non-entailment), eksperci 97%. Dla porównania ta sama populacja ma 92% na MNLI (Nangia i Bowman 2019), więc HANS jest dla ludzi trudniejszy niż MNLI. Kluczowe: błędy ludzi są zbalansowane między etykietami, a modeli skrajnie niezbalansowane, więc nie wynikają z tej samej heurystyki.
- **Augmentacja HANS-podobna:** po dodaniu 30 000 przykładów modele radzą sobie dobrze na HANS (wyjątek: DA tam, gdzie reprezentacja bag-of-words jest niewystarczająca). Wpływ na test MNLI niejednolity: BERT 84,4% vs 84,1% i ESIM 77,6% vs 77,3% (poprawa), ale DA 66,0% vs 72,4% i SPINN 63,9% vs 67,0% (pogorszenie).
- **Transfer między podprzypadkami:** częściowy. BERT dobrze transferuje na przykład na przysłówki zdaniowe, ale ma 0% na wyłączonych passives (entailment), bo w treningu zostały podobne passives z przeciwną etykietą. Wniosek autorów: modele odrzucają najszerszą wersję heurystyk, ale mogą wracać do niej w innych przypadkach.
- **Transfer na zewnętrzny zbiór (Dasgupta i in.):** augmentacja poprawia wynik skromnie dla długich przykładów i znacząco dla krótkich (hipoteza autorów: większość zdań HANS jest krótka).
- **Wniosek ogólny:** zbiór testowy z rozkładu treningowego bywa niewystarczający do oceny, czy model nauczył się zadania, a celowane zbiory diagnostyczne są potrzebne.

## Ograniczenia

- **Dane syntetyczne z szablonów:** 30 podprzypadków, małe słownictwo (rdzeń z Ettinger i in. 2018), krótkie i powtarzalne zdania, tylko angielski. Autorzy sami zauważają, że większość zdań jest krótka, i tak tłumaczą różnicę w wynikach transferu. Wynik "poniżej poziomu losowego" jest zaprojektowany: zbiór jest zbudowany tak, żeby model stosujący heurystykę zawodził, więc mierzy podatność, a nie ogólną trafność.
- **Wniosek o "przyjęciu heurystyk" jest wnioskiem z zachowania, nie z wnętrza modelu.** Autorzy mówią o zachowaniu "zgodnym" z heurystykami. Praca nie bada reprezentacji ani nie sprawdza, na które słowa model patrzy.
- **Rozróżnienie architektura vs dane jest niepełne:** autorzy przyznają, że BERT różni się od reszty pretrainingiem, więc nie da się rozdzielić wpływu architektury i ilości danych. Eksperymenty z augmentacją to "wstępna eksploracja" (sformułowanie autorów), bez odpowiedzi, ile przykładów przeciwnych potrzeba.
- **Dwie etykiety zamiast trzech:** ocena na HANS po scaleniu neutral i contradiction. Dla pracy z SNLI na 3 klasach to inna konfiguracja.
- **Modele trenowane na MNLI, nie na SNLI.** Liczby o częstości heurystyk w danych treningowych dotyczą MNLI. Autorzy przypuszczają (hipoteza, nie wynik), że podobne zjawisko dotyczy każdego zbioru NLI zebranego przez crowdsourcing.
- **Brak informacji o ziarnach i przedziałach ufności** w tekście (nie wiem, czy wyniki różnią się między uruchomieniami). Wyniki ludzi na MTurk po filtrowaniu (odrzucono 105 z 200 uczestników), więc jest to ocena wśród osób, które zaliczyły kontrole uwagi.
- **Praca z 2019 r.:** brak nowszych modeli, w tym DistilBERT. Wniosków nie wolno automatycznie przenosić na nasze modele.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Tło do sekcji o artefaktach w NLI (pytanie badawcze 3):** praca dokumentuje, że wysoka trafność na standardowym zbiorze NLI nie oznacza poprawnego wnioskowania, i wskazuje drugą rodzinę artefaktów obok tych, które mierzymy: heurystyki **składniowe** (nakładanie słów, podciągi, składniki), podczas gdy nasz test dotyczy artefaktów **hipotezy** (model zgaduje etykietę z samej hipotezy). Praca wprost przywołuje w pracy pokrewnej wyniki hypothesis-only (Poliak i in. 2018, Gururangan i in. 2018) jako odrębny problem. W dokumentacji rozdzielić te dwa pojęcia, żeby nie mieszać "heurystyka overlap" z "artefakt hipotezy".
- **Ostrożność przy interpretacji $M_H$:** heurystyka lexical overlap polega na słowach wspólnych dla przesłanki i hipotezy, więc model używający jej może mieć ważność rozłożoną na obu zdaniach. Wtedy $M_H$ nie musi być wysokie, mimo że model zawodzi w sposób opisany w pracy. Odwrotnie, wysokie $M_H$ nie mówi, czy to artefakt hipotezy, czy sygnał overlap. To uwaga z porównania opisów, nie wynik z tej pracy, do sprawdzenia na naszych danych (np. osobno dla par z dużym i małym nakładaniem słów).
- **Powiązanie z uwagą z notatki o e-SNLI:** adnotatorzy e-SNLI byli zachęcani, żeby nie podświetlać słów powtórzonych w obu zdaniach, a praca McCoy i in. sugeruje, że modele właśnie na takim nakładaniu mogą się opierać. To wzmacnia hipotezę z tamtej notatki, że niska zgodność metod z e-SNLI może częściowo wynikać z różnicy między tym, na czym polega model, a tym, co człowiek uznaje za ważne. Nadal hipoteza, nie ustalenie.
- **Opcjonalny dodatkowy test (do rozważenia, nie decyzja, poza obecnym planem):** HANS jest publiczny (repozytorium `tommccoy1/hans`) i mógłby posłużyć jako zewnętrzny test, czy nasz DistilBERT dostrojony na SNLI zachowuje się zgodnie z heurystykami. Zastrzeżenia: HANS używa 2 etykiet (trzeba scalić neutral i contradiction, tak jak w pracy) i jest przeznaczony dla modeli trenowanych na MNLI, więc przeniesienie na SNLI nie jest oczywiste. Zapytać o zakres z prowadzącym, zanim to wejdzie do planu.
- **Rozróżnienie wyjaśnień a zachowania:** praca wnioskuje o heurystykach z zachowania na zbiorze kontrolowanym, bez żadnej metody wyjaśniania. To uzupełnia nasz drugi tor: ważności z wyjaśnień jako wskaźnik tego samego zjawiska, z weryfikacją niezależnym testem interwencyjnym (podmiana przesłanki). Można w dokumentacji uzasadnić interwencję jako analog testu behawioralnego z tej pracy (kontrolowana zmiana wejścia, obserwacja predykcji).
- **Argument do analizy po etykietach:** wyniki HANS pokazują, że to, czy "brak zmiany po zmianie wejścia" jest błędem, zależy od etykiety (dla entailment model ma zmienić predykcję, dla non-entailment nie musi). To zgodne z naszym planem analizy testu interwencyjnego osobno dla każdej etykiety, i ten sam sposób myślenia (poprawna reakcja zależy od etykiety) można przywołać jako uzasadnienie.
- **Dlaczego nie ufać samej trafności:** argument do wstępu i do sekcji ograniczeń, że trafność na teście SNLI nie mówi, na czym model polega. Razem z notatkami o Jain i Wallace oraz Bastings i Filippova tworzy motywację, że ocena modeli i wyjaśnień wymaga dodatkowych testów.
- **Poza zakresem:** poprawianie modeli przez augmentację (sekcja 7), analiza drzew składniowych i SPINN nie wchodzą do projektu.

## Cytaty (krótkie, ze stronami)

- "fallible syntactic heuristics" (abstrakt, s. 3428)

## Pytania i wątpliwości

- Czy DistilBERT dostrojony na SNLI wykazuje zachowanie zgodne z heurystykami HANS (po scaleniu etykiet)? Do rozważenia jako opcjonalny test dodatkowy, ale wymaga decyzji o zakresie i konsultacji.
- Jak się ma $M_H$ do udziału słów wspólnych dla przesłanki i hipotezy? Do sprawdzenia na naszych wynikach (np. podział przykładów po stopniu nakładania słów), zanim zacznę to traktować jako wyjaśnienie wyników.
- Czy heurystyki z pracy (overlap) i artefakty hipotezy to rzeczywiście niezależne zjawiska w SNLI? Praca bada MNLI, więc dla SNLI to hipoteza. Przeczytać Dasgupta i in. 2018 (heurystyki w SNLI, nakładanie słów), Naik i in. 2018 (stress testy) oraz Gururangan i in. 2018 i Poliak i in. 2018 (artefakty hipotezy).
- Czy wyniki zależą od ziarna treningu? W tekście brak informacji, więc nie wiem.
- Kontynuacje pracy do przejrzenia: wersje HANS wykorzystywane w późniejszej literaturze o debiasingu NLI (z pamięci, do zweryfikowania, nie czytałem).
- Zweryfikować: numery stron dla ewentualnych dodatkowych cytatów (tu znane tylko dla abstraktu, s. 3428).