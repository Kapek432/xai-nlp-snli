# [Bowman i in., 2015] A large annotated corpus for learning natural language inference

**Link:** https://aclanthology.org/D15-1075 (PDF: https://aclanthology.org/D15-1075.pdf), EMNLP 2015, s. 632-642. Zbiór: nlp.stanford.edu/projects/snli/ (adres podany w pracy, nie sprawdzałem)  
**Data czytania:** 2026-10-11  
**Status:** przeczytany dokładnie (cały tekst, Tabele 1-7). Rysunków nie widziałem jako obrazów: Fig. 1 to instrukcja dla annotatorów (tekst), z Fig. 2 mam tylko liczby wyciągnięte z PDF, a Fig. 3 (architektura) i Fig. 4 (krzywa uczenia) znam z podpisów i opisu w tekście.  
**Grupa tematyczna:** dane (zbiór SNLI)

---

## Problem i teza

Do uczenia i oceny modeli wnioskowania z języka naturalnego (NLI) brakowało zbioru, który byłby jednocześnie duży, napisany przez ludzi i o jednoznacznych etykietach. Istniejące zbiory były za małe dla modeli neuronowych (RTE poniżej tysiąca przykładów, SICK ok. 4,5 tys. treningowych), częściowo generowane automatycznie albo obciążone niejednoznacznością koreferencji zdarzeń i encji. Autorzy wprowadzają SNLI: 570 152 pary zdań z etykietami wynikanie / sprzeczność / neutralność, zebrane przez crowdsourcing. Pokazują też, że przy takiej skali klasyfikator leksykalny i sieć LSTM osiągają porównywalne wyniki (ok. 78%), a reprezentacje wyuczone na SNLI dobrze się przenoszą na SICK.

## Metoda

Praca nie wprowadza metody wyjaśniania. Interesuje nas **procedura budowy zbioru**, bo od niej zależą artefakty, które chcemy badać.

- **Premisy:** podpisy zdjęć z korpusu Flickr30k (ok. 160 tys. podpisów, ok. 30 tys. obrazów), pokazywane **bez zdjęcia**. Dodatkowo ok. 4 tys. par z pilotażu na VisualGenome, wyłącznie w zbiorze treningowym (identyfikatory z prefiksem `vg`).
- **Hipotezy:** annotator (Amazon Mechanical Turk, ok. 2500 osób) dostaje podpis i **dla jednej premisy pisze trzy zdania naraz**, po jednym na każdą etykietę: na pewno prawdziwe (entailment), może prawdziwe (neutral), na pewno fałszywe (contradiction). Dane są więc zbalansowane ze względu na klasę z konstrukcji.
- **Kontrola koreferencji:** premisa i hipoteza mają opisywać tę samą scenę z tej samej perspektywy. Autorzy przyznają, że problem jest "mitigated", a nie rozwiązany (przypis 2).
- **Walidacja:** dla ok. 10% danych dodatkowe 4 oceny od annotatorów (razem 5 etykiet z etykietą autora). Etykieta złota to taka, którą wybrało co najmniej 3 z 5; jeśli nie ma większości, etykieta to "-" (ok. 2%) i takich przykładów autorzy nie używają ani w treningu, ani w ocenie.
- **Podział:** trening 550 152, dev 10 000, test 10 000. Każdy podpis Flickr występuje tylko w jednym zbiorze, a **wszystkie przykłady dev i test są zwalidowane**.

## Dane i konfiguracja eksperymentów

- **Statystyki (Tabela 2):** średnia długość premisy 14,1 tokenu, hipotezy 8,3 tokenu. Hipotezy skupiają się wokół 7 słów. Różnych słów (bez uwzględniania wielkości liter) 37 026. Parsowanie: 74,0% premis i 88,9% hipotez ma korzeń S.
- **Jakość etykiet (Tabela 3):** pojedyncza ocena zgodna ze złotą w 89,0%, złota zgodna z etykietą autora w 91,2%, brak złotej w 2,0%, jednomyślność wszystkich pięciu w 58,3%. Fleiss κ: sprzeczność 0,77, wynikanie 0,72, neutralność 0,60, ogółem 0,70. **Neutralność jest klasą najmniej spójną.**
- **Modele, wszystkie trenowane na pełnym zbiorze, dokładność 3-klasowa na teście:**
    - klasyfikator leksykalny (BLEU, różnica długości, nakładanie słów, unigramy i bigramy hipotezy, cross-unigramy i cross-bigramy): 78,2% (trening 99,7%), bez cross-bigramów 71,6%, wariant bez cech leksykalnych 50,4%,
    - enkodery zdań z klasyfikatorem na dwóch wektorach 100d (Fig. 3): suma słów 75,3%, RNN 72,2%, **LSTM 77,6%** (trening 84,8%),
    - modele z Excitement Open Platform oceniane tylko w wersji 2-klasowej (wynikanie vs reszta; baseline większościowy 66%): 71,9% i 72,2%, z zasobami leksykalnymi 75,0% (Tabela 4).
- **Ważne dla porównań z naszymi modelami:** w sekcji 3.3 zdania są kodowane **osobno** (żaden enkoder nie widzi drugiego zdania), a dopiero potem wektory łączy sieć klasyfikująca. Autorzy wprost wyłączają modele porównujące słowa obu zdań (koszt: brak "strong neural models" z interakcją).
- **Transfer na SICK (Tabela 7):** LSTM wyuczony na SNLI, douczony na SICK: 80,8% (SICK sam: 71,3%; SNLI sam na SICK: 46,7%). Zaznaczony stan wiedzy 84,6%, zgodność annotatorów ok. 84%.

## Wyniki i wnioski

- Skala zbioru ma znaczenie dla leksykalnego klasyfikatora i LSTM (krzywa uczenia, Fig. 4: dokładność wciąż rośnie przy pełnym zbiorze). Leksykalny klasyfikator przewyższa wariant bez cech leksykalnych już przy 100 przykładach treningowych (opis w tekście).
- Prosty model leksykalny (bez alignmentu i drzew) osiąga 78,2%. Autorzy sami piszą, że to zaskakujące, i tłumaczą to możliwością uczenia się struktur typu negacja czy modyfikacja przymiotnikowa z cross-bigramów.
- Analiza błędów (sekcja 3.4): wszystkie modele mylą się na relacjach leksykalnych (beach/surf, sprinter/runner), na wnioskowaniach wymagających wiedzy o świecie oraz tam, gdzie **"shortcut through lexical cues"** prowadzi na manowce (przykład: _throws sand toward the ocean_ / _can't stand the ocean_, wszystkie modele przewidują wynikanie, bo "throws" i "can't stand" są rozkładowo powiązane). Modele korzystają też z równoległej struktury temat/rema obu zdań, co zawodzi, gdy parafraza jest "odwrócona" (_A woman prepares ingredients..._ / _A soup bowl prepares a woman_; _bitten by a German shepherd_ / _A man bit a dog_).
- Wniosek główny: duży, wysokiej jakości zbiór pozwala trenować modele neuronowe do NLI i uczyć reprezentacje zdań.

## Ograniczenia

- **Artefaktów hipotezy praca nie bada.** Nie ma baseline'u "tylko hipoteza", nie ma analizy cech hipotezy względem etykiety. Najbliżej jest cecha 4 (unigramy i bigramy hipotezy), ale jest ona częścią większego klasyfikatora, a ablacje (Tabela 5) usuwają cechy leksykalne grupami i **nie izolują samej hipotezy**. Nie wolno więc cytować tej pracy jako dowodu ani zaprzeczenia artefaktów hipotezy. Zjawisko zostało pokazane w późniejszych pracach (z pamięci, **do zweryfikowania**: Gururangan i in. 2018, Poliak i in. 2018, Tsuchiya 2018).
- **Procedura zbierania może sama sprzyjać skrótom (moja hipoteza, praca tego nie twierdzi):** jeden annotator pisze trzy hipotezy do jednej premisy, na zadaną etykietę, bez obrazu. Hipotezy "na pewno fałszywe" i "może prawdziwe" mogą więc nieść własne wzorce (np. negacje, dodane szczegóły), niezależne od premisy. To uzasadnia sens naszego pytania badawczego 3, ale **nie jest wynikiem tej pracy**.
- **Zbalansowanie z konstrukcji** ma też drugą stronę dla naszego testu interwencyjnego: losowa premisa pochodzi z innej sceny, a zbiór zakłada tę samą scenę dla pary (to założenie jest rdzeniem kontroli koreferencji). Zgadza się to z naszym rozumowaniem, że po podmianie premisy sensowna jest sprzeczność lub neutralność, a wynikanie nie (zob. sekcja 4 harmonogramu).
- **Jedna domena:** podpisy zdjęć Flickr, krótkie i literalne zdania. Autorzy zauważają, że próba przeniesienia na RTE-3 zawiodła (zbyt mały zbiór i inny gatunek tekstu). Wyniki wyjaśnień na SNLI nie muszą uogólniać się na inne rodzaje NLI.
- **Nieporównywalność modeli:** enkodery osobne dla zdań, 100d, GloVe 300d, AdaDelta. To nie jest konfiguracja DistilBERT ani nasz BiLSTM, więc liczb dokładności (77,6% itp.) nie używamy jako punktu odniesienia dla własnych wyników bez zastrzeżenia.
- **Brak zmiennej "łatwy / trudny":** autorzy mają pięć etykiet na przykład (zwalidowane 10% danych), ale nie wykorzystują zgodności annotatorów do analizy modeli.
- **Niespójności w tekście (do ostrożnego cytowania):**
    - liczba zwalidowanych par: 56 941 we wstępie, 56 951 w Tabeli 3,
    - zdanie o "98% three-annotator consensus" i Tabela 3 (2,0% bez złotej etykiety) są zgodne, ale odsetek jednomyślnych podany jako "58%" (wstęp) i 58,3% (tabela) to ta sama wielkość z różnym zaokrągleniem,
    - tekst opisuje wariant "Unigrams Only" jako brak cech cross-bigram (cecha 6), a w opisie ablacji sformułowanie "leaving only the cross-unigram feature" nie mówi wprost, czy usuwa się także unigramy i bigramy hipotezy. Zakładam, że nie (jest to wniosek z kontekstu, do sprawdzenia w kodzie, jeśli będzie dostępny).
- Tabele ze statystykami długości (Fig. 2) są w PDF zapisane jako rozkład w tabeli tekstowej, więc liczby długości czytałem z niego, a kształtu rozkładu nie oceniałem wizualnie.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [x] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Źródło opisu zbioru SNLI** w dokumentacji (sekcja o danych): skład, rozmiary, procedura zbierania, walidacja, zasady etykiet. Przy cytowaniu liczb podajemy 570 152 par, w tym trening 550 152, dev i test po 10 000.
- **Przykłady bez złotej etykiety:** etykieta "-" dotyczy ok. 2% zwalidowanych par. W implementacji trzeba je odfiltrować (w popularnych kopiach zbioru oznaczone jako -1; z pamięci, **do sprawdzenia**) i zapisać w dokumentacji liczbę usuniętych przykładów.
- **Podzbiór testowy do wyjaśnień (500-1000):** dev i test są w całości zwalidowane, więc losujemy z testu. Losowanie warto **stratyfikować po etykiecie**, bo analizujemy test interwencyjny osobno dla każdej etykiety, a zbiór jest prawie zbalansowany (Tabela 3 mówi o niemal równym rozkładzie złotych etykiet).
- **Interpretacja M_H (udział hipotezy):** hipotezy są krótsze (średnio 8,3 vs 14,1 tokenu). Przy jednakowej ważności każdego słowa spodziewalibyśmy się udziału hipotezy rzędu 8,3 / (8,3 + 14,1) ≈ 0,37 (przybliżenie ze średnich, nie średnia z przykładów; tokeny w sensie parsera, nie wordpiece'y). To uzasadnia raportowanie średniej ważności na słowo osobno dla H i P oraz porównanie M_H z tą wartością odniesienia, a nie z 0,5.
- **Test interwencyjny z losową premisą:** zgodny z założeniem zbioru o tej samej scenie dla pary (Sekcja 2). Premisa z innej sceny przestaje opisywać ten sam kontekst, co wspiera nasze rozdzielenie analizy na etykiety. Ten sam argument można wpisać w dyskusję ograniczeń testu.
- **Pomysł do rozważenia (nie decyzja):** podział na przykłady "łatwe i trudne" z Etapu 4 można oprzeć na zgodności annotatorów (jednomyślne vs niejednomyślne), jeśli etykiety pięciu annotatorów są dostępne w używanej wersji zbioru. Dostępność pola do sprawdzenia przy przygotowaniu danych. Alternatywa: pewność modelu.
- **Obsługa pary zdań (decyzja metodologiczna z Etapu 2):** praca pokazuje wzorzec "dwa osobne enkodery plus klasyfikator" (Fig. 3). Dla BiLSTM/CNN jest to naturalne i daje atrybucje osobno dla P i H bez dodatkowych założeń, ale wtedy model nie ma interakcji słów między zdaniami. W DistilBERT mamy jedną sklejoną sekwencję. Wybór zapisać w dokumentacji i uwzględnić przy porównywaniu M_H między modelami (**hipoteza**, że architektura wpływa na M_H, do sprawdzenia).
- **Baseline diagnostyczny tylko na hipotezie:** nasz plan go zawiera, a praca go nie ma. Opis nowości względem tej pracy trzeba sformułować ostrożnie: robimy tylko to, czego Bowman i in. nie zrobili, a późniejsze prace to zbadały (Gururangan, Poliak, do przeczytania).
- **Argument do dyskusji o skrótach leksykalnych:** cytat z analizy błędów (shortcut przez wskazówki leksykalne) pokazuje, że autorzy już wtedy widzieli skłonność modeli do polegania na rozkładowych skojarzeniach słów. Ostrożnie: dotyczy modeli z 2015, nie wniosek o hipotezach.
- **Powiązanie z poprzednimi notatkami:**
    - Atanasova i in. używają e-SNLI (nakładka adnotacji słów na SNLI) i mają MAP dla zgodności z człowiekiem. Jeśli zdecydujemy się na dodatek "zgodność z e-SNLI", e-SNLI to osobny zasób (Camburu i in. 2018, z pamięci, do przeczytania), a nie część tej pracy,
    - Jain i Wallace badają SNLI z attention po przesłance i zapytaniem z hipotezy. Ten sam zbiór, inna reprezentacja pary niż u Bowmana (osobne enkodery) i inna niż w DistilBERT.
- **Modelu stąd nie bierzemy**, a metryki ani metody wyjaśniania w tej pracy nie ma.

## Cytaty (krótkie, ze stronami)

- "two orders of magnitude larger than all other resources of its type" (abstrakt, s. 632)
- "spurious patterns into the data" (o SICK, sekcja 2, s. 633)
- "shortcut this kind of inference through lexical cues" (sekcja 3.4, s. 639)

## Pytania i wątpliwości

- Czy w używanej wersji SNLI dostępne są pojedyncze etykiety pięciu annotatorów (do podziału łatwe/trudne)? Do sprawdzenia przy przygotowaniu danych w Etapie 2.
- Jak dokładnie tokenizowane są zdania w statystykach długości (tokeny parsera)? Dla M_H i długości w wordpiece'ach DistilBERT liczby będą inne, więc wartość odniesienia 0,37 trzeba policzyć na naszych danych.
- Czy artefakty hipotezy mają wpływ na wynik wierności (comprehensiveness i sufficiency) na SNLI? Praca tego nie dotyczy. Nasze pytanie 3 jest właśnie o to.
- Do przeczytania: Gururangan i in. 2018 (Annotation Artifacts in NLI Data), Poliak i in. 2018 (Hypothesis Only Baselines), Camburu i in. 2018 (e-SNLI). Nazwiska i tytuły z pamięci, **do potwierdzenia** przed dodaniem do bibliografii. Akapit syntezy dla grupy "dane" lepiej pisać po tych trzech, bo bez nich byłby opisem zbioru, a nie argumentem.
- Zweryfikować w PDF: numery stron cytatów (wzięte z numeracji stron w pobranym tekście, 632-642).