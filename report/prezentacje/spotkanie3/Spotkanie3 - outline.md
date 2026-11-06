# Spotkanie 3 - outline

Prezentacja: 41 slajdów, motyw AGH 16:9 jak poprzednio, bez dat kalendarzowych. Porównanie Transformerów z najwyższym wynikiem bez Transformera ma osobny wykres. Sześć jawnych placeholderów rezerwuje miejsce na pozostałe wyniki XAI i zestawienia.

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
16. **Wspólny kontrakt porównania metod** - Metody mogą liczyć ważność inaczej, ale muszą być oceniane przy tym samym modelu, celu i zestawie słów.
17. **IG: od punktu odniesienia do wkładu słowa** - IG przypisuje wkłady do zmiany wyniku względem wybranego odniesienia.
18. **Kontrola 1: czy suma wkładów się zgadza?** - Suma atrybucji powinna odtwarzać różnicę logitu między wejściem a odniesieniem.
19. **Kontrola 2: czy nasze IG zgadza się z Captum?** - Zgodność z Captum sprawdza implementację w identycznie ustawionym obliczeniu.
20. **Kontrola 3: czy wynik stabilizuje się?** - Akceptujemy wynik dopiero po sprawdzeniu sumy i stabilności poszczególnych wkładów.
21. **BiLSTM B: dostępność zaakceptowanych IG** - Braki IG są częścią wyniku.
22. **Jak mierzymy wierność wyjaśnień?** - Dwie metryki odpowiadają na różne pytania.
23. **SST-2: pełne XAI, wspólna próba** - Liczba ocen nie jest liczbą unikalnych tekstów.
24. **SST-2 / DistilBERT: usuwanie słów** - W tym ustawieniu LIME i SHAP wyraźnie przewyższają losowy ranking w obu metrykach.
25. **SST-2 / DistilBERT: maskowanie słów** - Ten sam ranking otrzymuje inne wartości wierności po zmianie usuwania na maskowanie.
26. **PolEmo2 / HerBERT: usuwanie słów** - Przy 20% LIME ma najwyższe comp., a SHAP najniższe suff. na pokazanym checkpointcie.
27. **PolEmo2 / HerBERT: maskowanie słów** - Przy 20% okluzja wyprzedza LIME w comp. po zmianie interwencji na maskowanie.
28. **SNLI / DistilBERT: usuwanie słów** - [PLACEHOLDER] SNLI: wierność wyjaśnień Transformerów, usuwanie słów.
29. **SNLI / DistilBERT: maskowanie słów** - [PLACEHOLDER] SNLI: wierność wyjaśnień Transformerów, maskowanie słów.
30. **CDSC-E / HerBERT: usuwanie słów** - [PLACEHOLDER] CDSC-E: wierność wyjaśnień Transformerów, usuwanie słów.
31. **CDSC-E / HerBERT: maskowanie słów** - [PLACEHOLDER] CDSC-E: wierność wyjaśnień Transformerów, maskowanie słów.
32. **Transformery EN/PL: porównanie wierności** - [PLACEHOLDER] Które obserwacje powtarzają się w EN/PL?
33. **Transformery: czy perturbacja zmienia ocenę metod?** - [PLACEHOLDER] Jak zmiana perturbacji wpływa na porównanie metod?
34. **SNLI / BiLSTM B: porównanie na walidacji** - Na tej próbie przy 20% IG przewyższa random, ale LIME, SHAP i okluzja/usuwanie mają korzystniejsze średnie od IG.
35. **CDSC-E / BiLSTM B: porównanie na walidacji** - Na CDSC-E największy spadek po usunięciu i najmniejszy po pozostawieniu słów osiągają przy 20% różne metody.
36. **Wynik zależy od sposobu perturbacji** - Sposób oceny może zmienić znak kontrastu.
37. **Przykład EN: te same słowa, różne atrybucje** - Krótki przykład EN ułatwia odczyt map.
38. **Przykład PL: wyjaśnienie pary zdań** - Polska para ujawnia także wkład interpunkcji.
39. **Aplikacja: co nowego jest dostępne?** - W aplikacji można już rzeczywiście wyjaśniać własne wejścia i porównywać metody XAI.
40. **Ograniczenia interpretacji** - Omawiamy ograniczenia badania, a nie status pobierania wyników.
41. **Wnioski i następny krok** - Podsumowujemy potwierdzone wyniki i wyznaczamy dalsze analizy.
