# Spotkanie 3 - outline

Prezentacja: 46 slajdów w motywie AGH 16:9 z pełnym zestawieniem XAI czterech zbiorów.

## Kolejność slajdów

1. **Tytuł** - Przejście od fundamentu do pomiarów.
2. **Plan prezentacji** - Sześć części wystąpienia.
3. **Od jakości predykcji do wierności wyjaśnień** - Pytania badawcze pozostają te same.
4. **Zakres dzisiejszego spotkania** - Zakres prezentacji obejmuje modele, kontrole i XAI wszystkich czterech zbiorów.
5. **Jakość predykcji: pełne zbiory testowe** - Jakość predykcji liczymy na pełnym teście, a nie na próbie do wyjaśnień.
6. **XAI: na ilu wejściach porównujemy wyjaśnienia?** - SST-2 porównujemy na 250 wspólnych wejściach; BiLSTM B jest oddzielną, małą diagnostyką.
7. **Kontrola IG: czy możemy ufać policzonym wkładom?** - Zgodność implementacji, suma i stabilność wkładów poprzedzają interpretację.
8. **Dlaczego diagnostyka BiLSTM B obejmuje po 6 par?** - Celowy dobór według długości służy kontroli numerycznej w ograniczonym budżecie.
9. **BiLSTM: reprezentacja tekstu i pary NLI** - Co faktycznie zmienia wariant B?
10. **Skąd 15 wariantów BiLSTM?** - Piętnaście to suma kombinacji zbioru, kodowania i embeddingów.
11. **Skąd 12 treningów Transformerów?** - Cztery zadania ze zbiorami razy trzy seedy dają dwanaście dostrojonych modeli.
12. **Strojenie a treningi końcowe** - Próby strojenia wybierają ustawienia, a treningi końcowe mierzą wynik po tym wyborze.
13. **BiLSTM: wyniki testowe EN** - W EN korzyść z B jest wyraźna w badanych wariantach.
14. **BiLSTM: wyniki testowe PL** - Na CDSC-E wariant B wyraźnie przewyższa A przy obu inicjalizacjach embeddingów.
15. **NLI: różnica B minus A** - Różnice liczymy po tych samych seedach.
16. **Transformery: wyniki testowe EN/PL** - Wszystkie modele transformerowe są już wytrenowane.
17. **Transformer a najlepszy model bez Transformera** - Transformery przewyższają najwyższy odnotowany wynik bez Transformera w każdym zbiorze pod względem średniego macro-F1.
18. **Jak porównujemy metody XAI?** - Dla tego samego modelu i tekstu każda metoda tworzy ranking słów. Każdy ranking oceniamy przez zmianę prawdopodobieństwa tej samej klasy po zmianie tekstu.
19. **IG: od punktu odniesienia do wkładu słowa** - IG przypisuje wkłady do zmiany wyniku względem wybranego odniesienia.
20. **Kontrola 1: czy suma wkładów się zgadza?** - Suma atrybucji powinna odtwarzać różnicę logitu między wejściem a odniesieniem.
21. **BiLSTM B: czy nasze IG zgadza się z Captum?** - Zgodność z Captum sprawdza implementację w identycznie ustawionym obliczeniu.
22. **BiLSTM B: czy wynik IG stabilizuje się?** - Akceptujemy wynik dopiero po sprawdzeniu sumy i stabilności poszczególnych wkładów.
23. **BiLSTM B: dostępność zaakceptowanych IG** - Braki IG są częścią wyniku.
24. **Dlaczego kontrola IG może się nie powieść?** - Rozdzielczość całkowania, możliwe załamania pochodnej i limit czasu mają różne znaczenie.
25. **Jak mierzymy wierność wyjaśnień?** - Dwie metryki odpowiadają na różne pytania.
26. **SST-2 / DistilBERT: usuwanie słów** - W tym ustawieniu LIME i SHAP wyraźnie przewyższają losowy ranking w obu metrykach.
27. **SST-2 / DistilBERT: maskowanie słów** - Ten sam ranking otrzymuje inne wartości wierności po zmianie usuwania na maskowanie.
28. **PolEmo2 / HerBERT: usuwanie słów** - Przy 20% LIME ma najwyższe comp., a SHAP najniższe suff. na pokazanym checkpointcie.
29. **PolEmo2 / HerBERT: maskowanie słów** - Przy 20% okluzja wyprzedza LIME w comp. po zmianie interwencji na maskowanie.
30. **SNLI / DistilBERT: usuwanie słów** - Przy 20% LIME ma najwyższe comp., a SHAP najniższe suff.
31. **SNLI / DistilBERT: maskowanie słów** - Maskowanie zbliża średnie suff. LIME i SHAP na pokazanym checkpointcie.
32. **CDSC-E / HerBERT: usuwanie słów** - Przy 20% LIME ma najwyższe comp., a IG-50 najniższe suff.; wynik IG nie ma kontroli zbieżności.
33. **CDSC-E / HerBERT: maskowanie słów** - Comp. LIME spada, a IG utrzymuje najniższe suff.
34. **Transformery EN/PL: porównanie wierności** - LIME prowadzi w comp. przy usuwaniu 20% słów na pokazanych checkpointach.
35. **Transformery: czy perturbacja zmienia ocenę metod?** - Po maskowaniu comp. LIME spada w czterech zbiorach, a suff. zmienia się w obu kierunkach.
36. **SNLI / BiLSTM B: porównanie na walidacji** - Na tej próbie przy 20% IG przewyższa random, ale LIME, SHAP i okluzja/usuwanie mają korzystniejsze średnie od IG.
37. **CDSC-E / BiLSTM B: porównanie na walidacji** - Na CDSC-E największy spadek po usunięciu i najmniejszy po pozostawieniu słów osiągają przy 20% różne metody.
38. **BiLSTM B/fastText: ocena zależy od perturbacji** - Porównanie Integrated Gradients z okluzją może wskazać inną lepszą metodę po zmianie sposobu oceny.
39. **Przykład SNLI: metody wskazują różne słowa** - IG i LIME wyróżniają „outside”, SHAP „People”, a okluzja „file”.
40. **Przykład PL: wyjaśnienie pary zdań** - Polska para ujawnia także wkład interpunkcji.
41. **XAI Transformerów: jak wypada każda metoda?** - LIME prowadzi w comp. w siedmiu z ośmiu ustawień, a w suff. najczęściej prowadzi SHAP.
42. **XAI Transformerów: ile trwa jedno wyjaśnienie?** - Zestawienie wierności uzupełniają czasy siedmiu metod.
43. **XAI BiLSTM B: liderzy zmieniają się po maskowaniu** - LIME prowadzi w comp. przy usuwaniu na obu próbach. Po maskowaniu na CDSC-E prowadzi okluzja z maską.
44. **Aplikacja: co nowego jest dostępne?** - Modele EN/PL, porównanie metod i comp./suff. na żywo oraz zapisane krzywe wierności i wyniki modeli.
45. **Ograniczenia interpretacji** - Omawiamy granice wniosków z użytych prób i ustawień.
46. **Wnioski i następny krok** - Podsumowujemy potwierdzone wyniki i wyznaczamy dalsze analizy.
