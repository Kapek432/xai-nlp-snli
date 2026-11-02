# Spotkanie 3 - outline

Prezentacja: 36 slajdów, motyw AGH 16:9 jak poprzednio, bez dat kalendarzowych. Osobno pokazujemy liczebności testów predykcji i prób XAI oraz pochodzenie liczby treningów. Osiem jawnych placeholderów rezerwuje miejsce na wyniki XAI i zestawienia.

## Kolejność slajdów

1. **Tytuł** - Przejście od fundamentu do pomiarów.
2. **Plan prezentacji** - Pięć części wystąpienia.
3. **Od jakości predykcji do wierności wyjaśnień** - Pytania badawcze pozostają te same.
4. **Zakres spotkania 3** - Zakres prezentacji obejmuje modele, kontrole i XAI wszystkich czterech zbiorów.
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
15. **Wspólny kontrakt porównania metod** - Porównanie wymaga stałego celu i wspólnych słów.
16. **IG: co sprawdzamy przed interpretacją?** - Kontrola numeryczna poprzedza interpretację.
17. **BiLSTM B: dostępność zaakceptowanych IG** - Braki IG są częścią wyniku.
18. **Jak mierzymy wierność wyjaśnień?** - Dwie metryki odpowiadają na różne pytania.
19. **SST-2: pełny odbiór XAI, wspólna próba** - Liczba ocen nie jest liczbą unikalnych tekstów.
20. **SST-2 / DistilBERT: usuwanie słów** - SST-2: ocena przez delete.
21. **SST-2 / DistilBERT: maskowanie słów** - SST-2: ta sama ocena z maskowaniem.
22. **PolEmo2 / HerBERT: usuwanie słów** - [PLACEHOLDER] PolEmo2: wierność wyjaśnień Transformerów, usuwanie słów.
23. **PolEmo2 / HerBERT: maskowanie słów** - [PLACEHOLDER] PolEmo2: wierność wyjaśnień Transformerów, maskowanie słów.
24. **SNLI / DistilBERT: usuwanie słów** - [PLACEHOLDER] SNLI: wierność wyjaśnień Transformerów, usuwanie słów.
25. **SNLI / DistilBERT: maskowanie słów** - [PLACEHOLDER] SNLI: wierność wyjaśnień Transformerów, maskowanie słów.
26. **CDSC-E / HerBERT: usuwanie słów** - [PLACEHOLDER] CDSC-E: wierność wyjaśnień Transformerów, usuwanie słów.
27. **CDSC-E / HerBERT: maskowanie słów** - [PLACEHOLDER] CDSC-E: wierność wyjaśnień Transformerów, maskowanie słów.
28. **Transformery EN/PL: porównanie wierności** - [PLACEHOLDER] Które obserwacje powtarzają się w EN/PL?
29. **Transformery: czy perturbacja zmienia ocenę metod?** - [PLACEHOLDER] Jak zmiana perturbacji wpływa na porównanie metod?
30. **SNLI / BiLSTM B: porównanie na walidacji** - SNLI B to kontrola diagnostyczna, nie benchmark populacyjny.
31. **CDSC-E / BiLSTM B: porównanie na walidacji** - CDSC-E: ta sama procedura, inne dane.
32. **Wynik zależy od sposobu perturbacji** - Sposób oceny może zmienić znak kontrastu.
33. **Przykład EN: te same słowa, różne atrybucje** - Krótki przykład EN ułatwia odczyt map.
34. **Przykład PL: wyjaśnienie pary zdań** - Polska para ujawnia także wkład interpunkcji.
35. **Ograniczenia interpretacji** - Omawiamy ograniczenia badania, a nie status pobierania wyników.
36. **Wnioski i następny krok** - Podsumowujemy potwierdzone wyniki i wyznaczamy dalsze analizy.
