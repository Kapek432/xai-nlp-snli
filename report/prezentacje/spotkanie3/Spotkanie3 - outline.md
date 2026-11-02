# Spotkanie 3 - outline

Prezentacja: 35 slajdów, motyw AGH 16:9 jak poprzednio, bez dat kalendarzowych. Dwa slajdy rozpisują liczbę wariantów BiLSTM i treningów Transformerów. Osiem jawnych placeholderów rezerwuje miejsce na wyniki XAI i zestawienia.

## Kolejność slajdów

1. **Tytuł** - Przejście od fundamentu do pomiarów.
2. **Plan prezentacji** - Pięć części wystąpienia.
3. **Od jakości predykcji do wierności wyjaśnień** - Pytania badawcze pozostają te same.
4. **Zakres spotkania 3** - Zakres prezentacji obejmuje modele, kontrole i XAI wszystkich czterech zbiorów.
5. **Dane i zakres wnioskowania** - Zakres próby określa zakres wniosku.
6. **BiLSTM: reprezentacja tekstu i pary NLI** - Co faktycznie zmienia wariant B?
7. **Skąd 15 wariantów BiLSTM?** - Piętnaście to suma kombinacji zbioru, kodowania i embeddingów.
8. **Skąd 12 treningów Transformerów?** - Cztery zadania ze zbiorami razy trzy seedy dają dwanaście dostrojonych modeli.
9. **Strojenie a treningi końcowe** - Próby strojenia wybierają ustawienia, a treningi końcowe mierzą wynik po tym wyborze.
10. **BiLSTM: wyniki testowe EN** - W EN korzyść z B jest wyraźna w badanych wariantach.
11. **BiLSTM: wyniki testowe PL** - Pretraining nie daje jednolitej przewagi.
12. **NLI: różnica B minus A** - Różnice liczymy po tych samych seedach.
13. **Transformery: wyniki testowe EN/PL** - Wszystkie modele transformerowe są już wytrenowane.
14. **Wspólny kontrakt porównania metod** - Porównanie wymaga stałego celu i wspólnych słów.
15. **IG: co sprawdzamy przed interpretacją?** - Kontrola numeryczna poprzedza interpretację.
16. **BiLSTM B: dostępność zaakceptowanych IG** - Braki IG są częścią wyniku.
17. **Jak mierzymy wierność wyjaśnień?** - Dwie metryki odpowiadają na różne pytania.
18. **SST-2: pełny odbiór XAI, wspólna próba** - Liczba ocen nie jest liczbą unikalnych tekstów.
19. **SST-2 / DistilBERT: usuwanie słów** - SST-2: ocena przez delete.
20. **SST-2 / DistilBERT: maskowanie słów** - SST-2: ta sama ocena z maskowaniem.
21. **PolEmo2 / HerBERT: usuwanie słów** - [PLACEHOLDER] PolEmo2: wierność wyjaśnień Transformerów, usuwanie słów.
22. **PolEmo2 / HerBERT: maskowanie słów** - [PLACEHOLDER] PolEmo2: wierność wyjaśnień Transformerów, maskowanie słów.
23. **SNLI / DistilBERT: usuwanie słów** - [PLACEHOLDER] SNLI: wierność wyjaśnień Transformerów, usuwanie słów.
24. **SNLI / DistilBERT: maskowanie słów** - [PLACEHOLDER] SNLI: wierność wyjaśnień Transformerów, maskowanie słów.
25. **CDSC-E / HerBERT: usuwanie słów** - [PLACEHOLDER] CDSC-E: wierność wyjaśnień Transformerów, usuwanie słów.
26. **CDSC-E / HerBERT: maskowanie słów** - [PLACEHOLDER] CDSC-E: wierność wyjaśnień Transformerów, maskowanie słów.
27. **Transformery EN/PL: porównanie wierności** - [PLACEHOLDER] Które obserwacje powtarzają się w EN/PL?
28. **Transformery: czy perturbacja zmienia ocenę metod?** - [PLACEHOLDER] Jak zmiana perturbacji wpływa na porównanie metod?
29. **SNLI / BiLSTM B: porównanie na walidacji** - SNLI B to kontrola diagnostyczna, nie benchmark populacyjny.
30. **CDSC-E / BiLSTM B: porównanie na walidacji** - CDSC-E: ta sama procedura, inne dane.
31. **Wynik zależy od sposobu perturbacji** - Sposób oceny może zmienić znak kontrastu.
32. **Przykład EN: te same słowa, różne atrybucje** - Krótki przykład EN ułatwia odczyt map.
33. **Przykład PL: wyjaśnienie pary zdań** - Polska para ujawnia także wkład interpunkcji.
34. **Ograniczenia interpretacji** - Omawiamy ograniczenia badania, a nie status pobierania wyników.
35. **Wnioski i następny krok** - Podsumowujemy potwierdzone wyniki i wyznaczamy dalsze analizy.
