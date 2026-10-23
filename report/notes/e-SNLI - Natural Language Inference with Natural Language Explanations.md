# [Camburu i in., 2018] e-SNLI: Natural Language Inference with Natural Language Explanations

**Link:** https://arxiv.org/abs/1812.01193 (PDF: https://arxiv.org/pdf/1812.01193), NeurIPS 2018 (informacja z bibliografii Thorne i in., w pobranym tekście brak danych o konferencji, do potwierdzenia)  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (cały tekst główny, tabele 1-3, bibliografia, dodatek B). Dodatek A (lista szablonów) w pobranym tekście jest zniekształcony, więc go nie czytałem. Rysunku 2 (architektura e-InferSent) nie widziałem, znam go tylko z podpisu i opisu. Rysunek 1 to przykłady, które są w tekście.  
**Grupa tematyczna:** dane (opis zbioru z adnotacjami wyjaśnień, podstawa miary zgodności z człowiekiem)

---

## Problem i teza

Autorzy rozszerzają SNLI o warstwę ludzkich wyjaśnień: dla każdej pary (przesłanka, hipoteza, etykieta) adnotator zaznacza słowa kluczowe dla relacji i pisze wyjaśnienie w języku naturalnym. Chcą pokazać, że taki zbiór (e-SNLI) pozwala trenować modele generujące pełnozdaniowe uzasadnienia, poprawiać uniwersalne reprezentacje zdań i badać transfer na inne zbiory NLI. Argumentują za wyjaśnieniami w języku naturalnym zamiast formalnego (zrozumiałe dla użytkownika, łatwe do zebrania). Dla naszego projektu najważniejszy jest **produkt uboczny**: podświetlone słowa, które autorzy wydają razem ze zbiorem i które sami proponują jako źródło nadzoru i oceny dla modeli attention i metod post-hoc.

## Metoda

To praca o danych, więc „metoda" to **protokół zbierania adnotacji** (Amazon Mechanical Turk, 6325 adnotatorów):

- Adnotator dostaje przesłankę, hipotezę i etykietę. Najpierw **podświetla słowa** uznane za kluczowe dla relacji, potem pisze wyjaśnienie, w którym musi użyć co najmniej połowy podświetlonych słów (w tej samej pisowni).
- **Ograniczenia zależne od etykiety:**
    - entailment: podświetlone przynajmniej jedno słowo w premisie,
    - contradiction: przynajmniej jedno słowo w premisie i jedno w hipotezie,
    - neutral: podświetlać wolno **tylko słowa hipotezy** (żeby podkreślić asymetrię relacji).
- Adnotatorów zachęcano, żeby skupiali się na „nieoczywistych" elementach, a nie na fragmentach przesłanki powtórzonych identycznie w hipotezie. Przy entailment mieli uzasadnić wszystkie części hipotezy, których nie ma w przesłance. Dla neutral i contradiction wyjaśnienie uznawano za poprawne, jeśli podaje przynajmniej jeden element.
- **Kontrola jakości:** sprawdzenia w przeglądarce (≥3 tokeny, brak kopii przesłanki lub hipotezy), filtr szablonów (odległość edycyjna < 10 od listy szablonów typu „Just because [premise] doesn't mean [hypothesis]"), ponowna adnotacja 11% wyjaśnień wykrytych jako szablonowe.
- **Liczba adnotacji:** jedno wyjaśnienie na parę w zbiorze treningowym i **trzy wyjaśnienia na parę w walidacyjnym i testowym**.
- Modele eksperymentalne: architektura InferSent (BiLSTM 2048 z max-poolingiem) z dodanym dekoderem LSTM do generowania wyjaśnień (e-InferSent) oraz wariant „najpierw wyjaśnienie, potem etykieta" (ExplainThenPredict, z attention lub bez).

## Dane i konfiguracja eksperymentów

- **Dane:** SNLI (570 tys. trójek), uzupełnione o wyjaśnienia i podświetlenia. Transfer testowany na SICK-E i MultiNLI. Reprezentacje oceniane przez SentEval.
- **Jakość adnotacji:** ręczna ocena losowej próbki 1000 przykładów (poprawność 0-1, z częściowymi punktami). **Łączny odsetek błędów 9,62%**, w tym 19,55% dla entailment, 7,26% dla neutral, 9,38% dla contradiction.
- **Ocena modeli:** perplexity i BLEU, ale BLEU uznają za niewiarygodną miarę (wynik modelu 22,40 praktycznie równy zgodności między adnotatorami 22,51). Dlatego ręczna ocena **pierwszych 100 przykładów testowych**.
- **Ziarna i istotność:** gdzie to stosowne, 5 ziaren z odchyleniem standardowym, test Welcha przy porównaniach reprezentacji.

## Wyniki i wnioski

- **Artefakty SNLI vs wyjaśnienia:** model widzący tylko hipotezę zgaduje etykietę w ok. 66-67% przypadków, ale poprawne wyjaśnienie w ok. 6,83% przykładów (pierwsze 100 testowych). Autorzy wnioskują, że na artefaktach trudniej uzasadniać niż zgadywać etykietę.
- **e-InferSent nie traci trafności:** test accuracy 83,96% (0,26) vs 84,01% (0,25) dla InferSent. Poprawne wyjaśnienia (ręcznie, dla poprawnych etykiet) tylko 34,68%.
- **Wyjaśnienie przed etykietą:** trafność spada do ok. 81,6-81,7%, a poprawność wyjaśnień rośnie do 49,8% (seq2seq) i 64,27% (z attention).
- **Reprezentacje:** e-InferSent istotnie lepszy od InferSent na 4 zadaniach SentEval, gorszy na jednym. Sama autoenkodowa baseline pogarsza wynik.
- **Transfer:** zyski w trafności bardzo małe (SICK-E 53,54 vs 53,27; MultiNLI 57,16 vs 57,00). Poprawne wyjaśnienia 30,64% na SICK-E i tylko 1,92% na MultiNLI.
- **Uwaga do pracy związanej:** autorzy uznają ekstrakcyjne wyjaśnienia (podzbiór słów) i attention za niewystarczające dla NLI, bo nie uchwytują asymetrii relacji (np. „woman -> person", a nie odwrotnie). Zdanie o tym, że miękkie attention często nie wskazuje wejść zrozumiałych dla człowieka, jest tu tezą bez własnego dowodu.

## Ograniczenia

- **Jakość podświetleń nie jest oceniana osobno.** Ocena poprawności (próbka 1000) dotyczy wyjaśnień tekstowych. Podświetlenia kontroluje się pośrednio (warunki zależne od etykiety, użycie połowy podświetlonych słów w wyjaśnieniu). Nie ma zgodności między adnotatorami dla samych podświetleń. Dla entailment błąd wyjaśnień sięga 19,55%, więc rozsądnie podejrzewać, że i podświetlenia mogą być tam mniej kompletne (to moja hipoteza, praca tego nie bada).
- **Podświetlenia nie są „prawdziwym" wyjaśnieniem modelu.** To człowiek uzasadnia znaną etykietę, więc mierzą wiarygodność dla człowieka (_plausibility_), a nie wierność modelowi. Powstały z założeniem, że adnotator zna etykietę.
- **Konwencja asymetrii:** dla neutral podświetlenia tylko w hipotezie, a w entailment wymóg dotyczy premisy (hipoteza nie jest wymagana). Rozkład podświetleń między zdaniami zależy więc od etykiety i od instrukcji, nie tylko od „natury" relacji.
- **Zachęta do pomijania powtórzeń:** słowa identyczne w obu zdaniach adnotatorzy mieli raczej nie podświetlać (zachęta, nie zakaz). Metody, które wskazują słowa wspólne dla przesłanki i hipotezy, mogą więc dostawać niższą zgodność, choć model faktycznie na nich polega.
- **Ocena modeli na 100 pierwszych przykładach testowych**, jednym oceniającym (z opisu), więc to wskaźnik orientacyjny. Jednolita próbka nie jest losowa.
- **Wyjaśnienia wygenerowane przez modele są niskiej jakości** (34-64%), a dla transferu na MultiNLI praktycznie bezużyteczne. Wnioski o „zaufaniu do modelu" przez wyjaśnienia są więc słabo poparte.
- **Tylko angielski, tylko SNLI** (obraz świata z zadań opisów obrazów Flickr30k, co widać w przykładach). Brak odniesienia do modeli transformerowych (praca z 2018 r.).
- **W tekście nie opisano formatu pliku z podświetleniami** (tokenizacja, indeksy, sposób zapisu), więc do sprawdzenia w repozytorium z dostępem do danych.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [x] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Źródło danych do opcjonalnej zgodności z e-SNLI (Etap 3):** to praca opisująca zbiór, który mamy w planie (SNLI z e-SNLI). Opis protokołu daje wszystko, co trzeba zapisać w dokumentacji o danych: kto i jak adnotował, ile adnotacji na przykład, jaki jest odsetek błędów.
- **Które podziały do zgodności:** w walidacyjnym i testowym zbiorze są **3 adnotacje na parę**, w treningowym jedna. Dla stałego podzbioru testowego do wyjaśnień (500-1000 przykładów) bierzemy zatem test, gdzie mamy trzy adnotacje. Trzeba zdecydować, jak je łączyć: suma (jak u Thorne i in.), przecięcie, głosowanie większościowe lub średnia po adnotatorach. Autorzy e-SNLI tego nie rozstrzygają, a wybór zmienia precyzję i recall (suma zwiększa zbiór „prawidłowych" słów). Zapisać jako decyzję metodologiczną.
- **Reguły zależne od etykiety wpływają na metrykę:**
    - **neutral:** adnotacje tylko w hipotezie, więc przy zgodności dla premisy przykłady neutralne trzeba wyłączyć. **To potwierdza to, co w notatce o Thorne i in. oznaczyłem jako „do zweryfikowania" (wniosek z opisu R2), więc zastrzeżenie można uznać za zweryfikowane** na podstawie źródła,
    - **entailment:** wymagana jest premisa, a hipoteza nie musi mieć podświetleń,
    - **contradiction:** oba zdania muszą mieć podświetlenia. Wniosek: zgodność liczymy osobno dla premisy i hipotezy, z uwzględnieniem etykiety, i nie traktujemy braku podświetlenia jako błędu metody.
- **Wpływ instrukcji „nie podświetlaj powtórzeń":** słowa wspólne w obu zdaniach są rzadziej podświetlane. To może zniekształcać zgodność dla metod, które według modelu słusznie je wskazują (zob. notatki o Madsen i in. i Thorne i in. o nakładaniu się słów). Przy interpretacji wyników traktować to jako możliwe wyjaśnienie niskiej zgodności, nie jako pewnik, i najlepiej sprawdzić na przykładzie.
- **Zadanie dla metryk wierności:** praca potwierdza, że podświetlenia e-SNLI to wiarygodność dla człowieka, więc w dokumentacji trzymać rozdział: wierność (ERASER) to rdzeń, zgodność z e-SNLI to osobna oś (zgodnie z rozróżnieniem _faithful_ vs _plausible_ z notatki o Wiegreffe i Pinter).
- **Argument do dyskusji o ograniczeniach atrybucji na poziomie słów:** autorzy zauważają, że wektor ważności słów nie rozróżnia kierunku relacji (woman -> person vs person -> woman). To uzasadnia, dlaczego w sekcji ograniczeń wspomnimy, że ważności na poziomie słów nie opisują relacji między parami słów w NLI.
- **Szacunki jakości danych do dokumentacji:** 9,62% błędów w próbce 1000 (entailment 19,55%) warto podać przy opisie danych jako zastrzeżenie. Dotyczy wyjaśnień tekstowych, więc nie przenosić wprost na jakość podświetleń.
- **Tło do sekcji stanu wiedzy:** zbiór, który łączy NLI z ludzkimi wyjaśnieniami, oraz propozycja autorów, żeby podświetlenia służyły do nadzoru i oceny modeli attention i metod post-hoc. Pracą, która to realizuje, jest Thorne i in. 2019 (osobna notatka).
- **Poza zakresem:** generowanie wyjaśnień w języku naturalnym, reprezentacje zdań i transfer nie wchodzą do naszego projektu.

## Cytaty (krótkie, ze stronami)

- "source of supervision and evaluation" (sekcja 6, o podświetlonych słowach; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Jak połączyć trzy adnotacje podświetleń dla jednego przykładu w testowym zbiorze (suma, przecięcie, głosowanie) i jak ten wybór zmienia wyniki zgodności? Do decyzji w Etapie 3 i zapisania, najlepiej z krótką analizą czułości.
- W jakim formacie i z jaką tokenizacją są dostępne podświetlenia? Do sprawdzenia w repozytorium e-SNLI i w wersji ze zbioru Hugging Face (nie wiem, czy ta wersja zawiera podświetlenia), przed ustaleniem mapowania na nasze słowa w interfejsie.
- Czy brak podświetlenia słów wspólnych dla obu zdań istotnie obniża zgodność metod, które je wskazują? Do sprawdzenia na naszych wynikach, zanim zacznę to traktować jako wyjaśnienie.
- Jak raportować zgodność dla przykładów, w których zbiór podświetleń jest pusty dla jednego ze zdań? Do ustalenia razem z decyzją o neutral.
- Do przeczytania: Gururangan i in. 2018 oraz Poliak i in. 2018 (artefakty adnotacji w SNLI), Dasgupta i in. 2018 (heurystyki w SNLI, nakładanie się słów), Das i in. 2016 (ludzka uwaga w VQA jako analog oceny attention przez podświetlenia).
- Zweryfikować: dane konferencji (NeurIPS 2018), numer strony cytatu.