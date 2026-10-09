# [Madsen i in., 2021] Post-hoc Interpretability for Neural NLP: A Survey

**Link:** https://arxiv.org/abs/2108.04840 (PDF: https://arxiv.org/pdf/2108.04840) **Data czytania:** 2026-10-09 **Status:** przeczytany dokładnie (sekcje 1-6 i 16-18); sekcje 7-15 (adversarial, influential examples, counterfactuals, język naturalny, koncepty, słownik, ensemble, informacja lingwistyczna, reguły) przejrzane ogólnie **Grupa tematyczna:** przegląd (z mocnym wątkiem: ocena wyjaśnień)

---

## Problem i teza

Autorzy (Mila, Kanada) porządkują metody interpretowalności post-hoc dla sieci neuronowych w NLP według tego, **w jaki sposób komunikują wyjaśnienie człowiekowi** (ważność tokenów, przykłady adversarialne, przykłady wpływowe, kontrfaktyczne, język naturalny, koncepty, słownik, reguły itd.), a nie według architektury modelu. Tezą przewodnią jest to, że walidacja wyjaśnień (tzw. _groundedness_) jest często pomijana i słabo ustandaryzowana, więc dla każdej metody opisują, jak była sprawdzana. Do tego cały przegląd jest ujęty w jedną tabelę (Table 1) jako mapa dziedziny.

## Metoda

To przegląd, więc „metoda" oznacza tu konstrukcję taksonomii:

- **Oś 1 (wiersze): sposób komunikacji**, uporządkowany od niskiej do wysokiej abstrakcji. Podział na wyjaśnienia lokalne (jedna obserwacja), klasowe i globalne.
- **Oś 2 (kolumny): jakiej informacji używa metoda**: black-box, dostęp do zbioru danych, gradient, macierz embeddingów, white-box, specyficzne dla modelu.
- **Post-hoc vs intrinsic.** Post-hoc działa po treningu i nie zmienia jakości modelu, intrinsic jest interpretowalne z konstrukcji. Autorzy podkreślają, że samo „intrinsic" to tylko twierdzenie do zweryfikowania (cytują Jacovi i Goldberg), czego przykładem jest spór o attention.
- **Trzy rodzaje ewaluacji** za Doshi-Velez i Kim 2017:
    - _application-grounded_ (w docelowym zastosowaniu, rzadko stosowana w NLP),
    - _human-grounded_ (czy wyjaśnienie pomaga człowiekowi, np. przewidzieć zachowanie modelu),
    - _functionally-grounded_ (inaczej wierność / _faithfulness_: czy wyjaśnienie odzwierciedla model).
- **Wyjaśnienia typu „input features" (sekcja 6)**, najbliższe naszemu projektowi:
    - _gradient_: gradient względem wejścia. W NLP trzeba zredukować wymiar słownika (np. normą L_p), więc nie rozróżnia wpływu dodatniego i ujemnego. Uzasadnienie opiera się na modelu liniowym, a dla nieliniowych to tylko przybliżenie Taylora pierwszego rzędu.
    - _Integrated Gradients (IG)_: całkuje gradient między baseline'em (zwykle puste wejście / padding) a wejściem. Motywowany aksjomatami _sensitivity_ i _completeness_. Autorzy relacjonują krytykę: w widzeniu komputerowym kwestionowano jego wierność, a w NLP wierność okazuje się zależna od zadania (m.in. Bastings i in.). Jedną z możliwych przyczyn jest mnożenie przez wejście (x − b).
    - _LIME_: próbkuje otoczenie i dopasowuje regresję logistyczną z regularyzacją L1, więc wyjaśnienie jest rzadkie. Wagi mogą być dodatnie i ujemne. Kłopot to sposób próbkowania: oryginalnie BoW z odległością cosinusową, co może nie pasować do przestrzeni modelu. Nowsze podejścia maskują słowa, co wymaga modelu przyjmującego maskowanie.
    - _Kernel SHAP_: aproksymacja wartości Shapleya (ważone próbkowanie koalicji cech, praca na logitach), a _Partition SHAP_ z biblioteki `shap` obniża koszt z 2^M do rzędu M². Wymaga, żeby zamaskowane wejście nadal było poprawnym wejściem.
    - _Anchors_: lista słów będąca „wystarczającą" do utrzymania predykcji (precyzja i pokrycie).

## Dane i konfiguracja eksperymentów

Praca nie ma własnych eksperymentów. Przykłady są **fikcyjne**, oparte na Stanford Sentiment Treebank (SST), jako wspólny, powtarzalny przykład ilustracyjny we wszystkich sekcjach. Autorzy zaznaczają, że wizualizacje są optymistyczne i pokazują najlepszy przypadek. Dla każdej metody opisują natomiast, jak jej oryginalni autorzy ją walidowali. Typowe strategie dla wierności wyjaśnień typu input features (sekcja 4):

- porównanie z modelem z natury interpretowalnym (np. regresja logistyczna),
- porównanie z innymi metodami post-hoc,
- aksjomaty (np. IG),
- porównanie z losowymi wyjaśnieniami.

## Wyniki i wnioski

- **Brak konsensusu, jak mierzyć interpretowalność** (a w szczególności wierność wyjaśnień typu input features). Każda praca proponuje własne miary, a nawet ustalone testy bywają modyfikowane, co obniża porównywalność.
- **Brak złotych etykiet:** nie da się dostarczyć „poprawnego wyjaśnienia" jako wzorca (bo gdyby człowiek mógł, wyjaśnienie nie byłoby potrzebne). Zostają miary zastępcze i aksjomaty, ale można je formułować w sposób zasadniczy.
- **Niewiele walidacji funkcjonalnej w NLP**, szczególnie dla przykładów wpływowych, kontrfaktycznych, konceptów i informacji lingwistycznej.
- **Sugestia, że uniwersalna, wierna metoda post-hoc dla input features może w ogóle nie istnieć** (analogia do no-free-lunch). Stąd trend w kierunku metod specyficznych dla architektury (np. oparte na attention), choć część badaczy się z tym nie zgadza.
- **Krytyka metod opartych na perturbacjach (LIME, SHAP):** można zbudować model adwersarialny, który zachowuje się „etycznie" na perturbowanych wejściach, a inaczej na prawdziwych. Wierność tych metod zakłada więc brak złośliwego treningu.
- **Synergie:** metody z różnych kategorii korzystają z siebie nawzajem (np. HotFlip i MiCE używają gradientu względem wejścia), więc krytyka wierności input features uderza też w metody od nich zależne.
- **Postulaty:** więcej prac o samym mierzeniu interpretowalności, więcej wyjaśnień klasowych, więcej metod dla zadań sequence-to-sequence.

## Ograniczenia

- **Brak porównań ilościowych**: autorzy sami piszą, że nie istnieje jednolity benchmark. Nie dowiemy się stąd, która metoda wypada lepiej.
- **Selektywny zakres**: dla input features i informacji lingwistycznej pokazują tylko „progresję dziedziny", nie pełny przegląd. Anchors, IG i LIME opisano zwięźle.
- **Brak opisu konkretnych metryk wierności opartych na usuwaniu słów** (_comprehensiveness_, _sufficiency_, ERASER): w przeczytanym tekście ich nie znalazłem, więc trzeba je cytować osobno.
- **Attention** pojawia się tylko jako przykład metody intrinsic i przedmiot sporu (sprzeczne wnioski z kilku prac). Nie ma tu omówienia attention rollout.
- **Zadania z parami zdań (NLI)** nie są omawiane z perspektywy atrybucji słów. NLI pojawia się tylko przy sondach behawioralnych (McCoy i in., zbiór HANS) i w przykładzie reguł neuronów.
- **Przegląd z 2021 r.**: nie obejmuje nowszych prac (np. o wierności i zgodności z człowiekiem po 2021).
- Pobrany tekst urywał się na początku podsumowania (sekcja 19), więc to jedyna część, której nie widziałem.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Tło / struktura sekcji stanu wiedzy:** Table 1 pozwala jednoznacznie umieścić nasze metody w taksonomii: IG, LIME, SHAP to lokalne wyjaśnienia typu _input features_ (odpowiednio: gradient, black-box + dataset, black-box), a attention rollout to metoda specyficzna dla modelu. Dobry punkt wyjścia do akapitu „czym są i jak się różnią" oraz do uzasadnienia, dlaczego porównujemy metody w obrębie jednej kategorii (zgodnie z uwagą, że metody o podobnej selektywności powinny rywalizować o wierność).
- **Argument do dyskusji / uzasadnienie metodologii:**
    - brak konsensusu i brak złotych etykiet uzasadniają, dlaczego rdzeniem oceny jest wierność, a nie „czy wygląda sensownie",
    - porównanie z losowymi ważnościami i z wagami regresji logistycznej to dwie z czterech strategii wymienionych w sekcji 4, więc nasz plan (losowy baseline, baseline interpretowalny jako punkt odniesienia) ma tu wprost poparcie,
    - krytyka IG (wierność zależna od zadania) i krytyka metod perturbacyjnych (model adwersarialny) to gotowe punkty do sekcji „ograniczenia / zagrożenia dla trafności".
- **Decyzje implementacyjne podpowiedziane przez przegląd (do przemyślenia, to moje wnioski, nie tezy autorów):**
    - dla LSTM/CNN sprawdzić, czy zamaskowane wejście pozostaje poprawne (zastrzeżenie dotyczące SHAP), i opisać wybór maskowania jako decyzję metodologiczną,
    - dla IG zapisać wybór baseline'u (autorzy podają padding / puste wejście) i sposób agregacji po wymiarze embeddingu. Sama norma gubi znak wpływu, więc dla wyjaśnień ze znakiem lepiej agregować inaczej,
    - w sekcji o NLI przy interpretacji wyników pamiętać o heurystykach znanych z HANS (m.in. nakładanie się słów między przesłanką a hipotezą). Może to tłumaczyć, że wyjaśnienia wskazują słowa wspólne dla obu zdań.
- Samej metryki (comprehensiveness / sufficiency) stąd **nie** bierzemy, ale praca dobrze motywuje, po co ją stosujemy.

## Cytaty (krótkie, ze stron)

- "inherently impossible to provide gold labels for what is a correct explanation" (sekcja 18, _Measuring Interpretability_; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Jak to wygląda po 2021? Warto dopisać nowsze prace o ocenie wierności i o porównaniach metod (poza tym przeglądem).
- Skąd wziąć definicje _comprehensiveness_ i _sufficiency_? Do przeczytania oryginał ERASER (DeYoung i in.), bo ten przegląd go nie opisuje.
- Dla attention: do zebrania prace stojące po obu stronach sporu „attention jako wyjaśnienie" (Jain i Wallace vs Wiegreffe i Pinter), które przegląd tylko sygnalizuje.
- Czy krytyka perturbacyjności LIME/SHAP (model adwersarialny) ma praktyczne znaczenie dla naszych modeli trenowanych bez złych intencji? Raczej nie, ale warto to jedną linijką zaznaczyć w ograniczeniach.
- Prace przywoływane w przeglądzie do sprawdzenia: Doshi-Velez i Kim 2017, Jacovi i Goldberg 2020, Miller 2019, Sundararajan i in. 2017 (IG), Lundberg i Lee 2017 (SHAP), Bastings i in. (wierność na zadaniach syntetycznych), McCoy i in. 2019 (HANS).