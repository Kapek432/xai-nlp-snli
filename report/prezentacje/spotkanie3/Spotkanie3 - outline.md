# Spotkanie 3 - outline

Prezentacja: 42 slajdy w motywie AGH 16:9 z pełnym zestawieniem XAI czterech zbiorów.

## Kolejność slajdów

1. **Tytuł** - Przejście od fundamentu do pomiarów.
2. **Plan prezentacji** - Sześć części wystąpienia.
3. **Od jakości predykcji do wierności wyjaśnień** - Pytania badawcze pozostają te same.
4. **Zakres dzisiejszego spotkania** - Zakres prezentacji obejmuje modele, kontrole i XAI wszystkich czterech zbiorów.
5. **Jakość predykcji: pełne zbiory testowe** - Jakość predykcji liczymy na pełnym teście, a nie na próbie do wyjaśnień.
6. **XAI: na ilu wejściach porównujemy wyjaśnienia?** - SST-2 porównujemy na 250 wspólnych wejściach; BiLSTM B jest oddzielną, małą diagnostyką.
7. **BiLSTM: reprezentacja tekstu i pary NLI** - Co faktycznie zmienia wariant B?
8. **Skąd 15 wariantów BiLSTM?** - Piętnaście to suma kombinacji zbioru, kodowania i embeddingów.
9. **Skąd 12 treningów Transformerów?** - Cztery zadania ze zbiorami razy trzy seedy dają dwanaście dostrojonych modeli.
10. **Strojenie a treningi końcowe** - Próby strojenia wybierają ustawienia, a treningi końcowe mierzą wynik po tym wyborze.
11. **BiLSTM: wyniki testowe EN** - W EN korzyść z B jest wyraźna w badanych wariantach.
12. **BiLSTM: wyniki testowe PL** - Na CDSC-E wariant B wyraźnie przewyższa A przy obu inicjalizacjach embeddingów.
13. **NLI: różnica B minus A** - Różnice liczymy po tych samych seedach.
14. **Transformery: wyniki testowe EN/PL** - Wszystkie modele transformerowe są już wytrenowane.
15. **Transformer a najlepszy model bez Transformera** - Transformery przewyższają najwyższy odnotowany wynik bez Transformera w każdym zbiorze pod względem średniego macro-F1.
16. **Jak porównujemy metody XAI?** - Dla tego samego modelu i tekstu każda metoda tworzy ranking słów. Każdy ranking oceniamy przez zmianę prawdopodobieństwa tej samej klasy po zmianie tekstu.
17. **IG: od punktu odniesienia do wkładu słowa** - IG przypisuje wkłady do zmiany wyniku względem wybranego odniesienia.
18. **Kontrola 1: czy suma wkładów się zgadza?** - Suma atrybucji powinna odtwarzać różnicę logitu między wejściem a odniesieniem.
19. **BiLSTM B: czy nasze IG zgadza się z Captum?** - Zgodność z Captum sprawdza implementację w identycznie ustawionym obliczeniu.
20. **BiLSTM B: czy wynik IG stabilizuje się?** - Akceptujemy wynik dopiero po sprawdzeniu sumy i stabilności poszczególnych wkładów.
21. **BiLSTM B: dostępność zaakceptowanych IG** - Braki IG są częścią wyniku.
22. **Jak mierzymy wierność wyjaśnień?** - Dwie metryki odpowiadają na różne pytania.
23. **SST-2 / DistilBERT: usuwanie słów** - W tym ustawieniu LIME i SHAP wyraźnie przewyższają losowy ranking w obu metrykach.
24. **SST-2 / DistilBERT: maskowanie słów** - Ten sam ranking otrzymuje inne wartości wierności po zmianie usuwania na maskowanie.
25. **PolEmo2 / HerBERT: usuwanie słów** - Przy 20% LIME ma najwyższe comp., a SHAP najniższe suff. na pokazanym checkpointcie.
26. **PolEmo2 / HerBERT: maskowanie słów** - Przy 20% okluzja wyprzedza LIME w comp. po zmianie interwencji na maskowanie.
27. **SNLI / DistilBERT: usuwanie słów** - Przy 20% LIME ma najwyższe comp., a SHAP najniższe suff.
28. **SNLI / DistilBERT: maskowanie słów** - Maskowanie zbliża średnie suff. LIME i SHAP na pokazanym checkpointcie.
29. **CDSC-E / HerBERT: usuwanie słów** - Przy 20% LIME ma najwyższe comp., a IG-50 najniższe suff.; wynik IG nie ma kontroli zbieżności.
30. **CDSC-E / HerBERT: maskowanie słów** - Comp. LIME spada, a IG utrzymuje najniższe suff.
31. **Transformery EN/PL: porównanie wierności** - LIME prowadzi w comp. przy usuwaniu 20% słów na pokazanych checkpointach.
32. **Transformery: czy perturbacja zmienia ocenę metod?** - Po maskowaniu comp. LIME spada w czterech zbiorach, a suff. zmienia się w obu kierunkach.
33. **SNLI / BiLSTM B: porównanie na walidacji** - Na tej próbie przy 20% IG przewyższa random, ale LIME, SHAP i okluzja/usuwanie mają korzystniejsze średnie od IG.
34. **CDSC-E / BiLSTM B: porównanie na walidacji** - Na CDSC-E największy spadek po usunięciu i najmniejszy po pozostawieniu słów osiągają przy 20% różne metody.
35. **Wynik zależy od sposobu perturbacji** - Sposób oceny może zmienić znak kontrastu.
36. **Przykład EN: te same słowa, różne atrybucje** - Krótki przykład EN ułatwia odczyt map.
37. **Przykład PL: wyjaśnienie pary zdań** - Polska para ujawnia także wkład interpunkcji.
38. **XAI Transformerów: jak wypada każda metoda?** - LIME prowadzi w comp. w siedmiu z ośmiu ustawień, a w suff. najczęściej prowadzi SHAP.
39. **XAI BiLSTM B: liderzy zmieniają się po maskowaniu** - LIME prowadzi w comp. przy usuwaniu na obu próbach. Po maskowaniu na CDSC-E prowadzi okluzja z maską.
40. **Aplikacja: co nowego jest dostępne?** - Modele EN/PL, porównanie metod i comp./suff. na żywo oraz zapisane krzywe wierności i wyniki modeli.
41. **Ograniczenia interpretacji** - Omawiamy granice wniosków z użytych prób i ustawień.
42. **Wnioski i następny krok** - Podsumowujemy potwierdzone wyniki i wyznaczamy dalsze analizy.
