# Spotkanie 4 - plan mówienia

### 1. Strona tytułowa

Pokazujemy końcową wersję wyników po kontrolach zbieżności IG. H1 obejmuje 672 warunki, z których 527 zaakceptowano; H2, e-SNLI i kontrolę długości H4 przeliczono na wspólnych zaakceptowanych podzbiorach. Historyczne pomiary podmiany, BiLSTM i kosztu pozostają oznaczone osobno.

### 2. Plan prezentacji

Pokaż kolejność nowych analiz. Po części badawczej przejdź do demonstracji i zbierz wnioski.

### 3. Co sprawdziliśmy od spotkania 3?

Jednym zdaniem przypomnij, że na spotkaniu 3 pokazaliśmy jakość modeli oraz wierność ich wyjaśnień. Zacznij od podmiany przesłanki. Potem pokaż zgodność z e-SNLI, wrażliwość metod na ustawienia, porównanie A/B na teście i koszt wyjaśnień.

### 4. Jak mierzymy reakcję na podmianę przesłanki?

Dla każdej oryginalnej pary wybieramy klasę przewidzianą przez model i śledzimy jej prawdopodobieństwo po pięciu podmianach. Wszystkie modele dostają te same podmiany. Różnica to prawdopodobieństwo przed podmianą minus średnia po podmianach. Podmiana może zmienić prawidłową relację semantyczną, dlatego mierzymy reakcję modelu i nie wyliczamy accuracy po podmianie.

### 5. Reakcja na podmianę zależy od klasy

Lewy panel pokazuje DistilBERT na SNLI, a prawy HerBERT na CDSC-E. Porównujemy klasy rzeczywiste w ramach każdego zbioru. Przy seedzie 42 najmniejszy spadek w SNLI przypada na sprzeczność, około 15,0 p.p., a w CDSC-E na neutralność, około 4,1 p.p. Ten porządek najniższych wyników utrzymał się przy seedach 43 i 44. Grupa sprzeczności CDSC-E ma tylko 16 par, co widać po szerokim przedziale.

### 6. Ile atrybucji przypada na hipotezę?

Najpierw wróć do pytania H4. Jeśli wyjaśnienie koncentruje się na hipotezie, czy podmiana przesłanki wywołuje słabszą reakcję modelu? W przykładzie 6 jednostek bezwzględnej atrybucji przypada na hipotezę i 4 na przesłankę, więc udział hipotezy wynosi 60%. To opis wyjaśnienia dla danej pary. Reakcję modelu mierzymy osobno przez podmianę przesłanki.

### 7. Udział hipotezy po kontroli długości i klasy

Surowy udział hipotezy zależy od jej długości. Kontrolujemy rangi widocznych długości obu segmentów i klasę. Dla LIME103 na SNLI częściowa korelacja wynosi -0,325, a dla okluzji na CDSC-E -0,440, na pełnych 250 parach. Nowe IG analizujemy osobno na zaakceptowanych podzbiorach: SNLI n=234, rho=-0,033 i przedział obejmujący zero; CDSC-E n=218, rho=-0,180 i przedział ujemny. Nie porównuj tych średnich wprost z pełną kohortą ani nie interpretuj jako dowodu przyczynowego.

### 8. Jak silnie model reaguje na zmianę każdego zdania?

To osobna historyczna interwencja oparta na IG-50, a nie powtórzenie z nową kontrolą zbieżności. Dla każdej pary ustalona jest oryginalna klasa. Budżet wynosi 20% słów całej pary, ograniczone długością krótszego segmentu. Zmieniamy tę samą liczbę słów w obu zdaniach, co nie oznacza tego samego odsetka segmentu. Wynik opisuje wybraną perturbację.

### 9. Czy IG i model z samą hipotezą wskazują te same słowa?

Porównanie IG z TF-IDF jest historycznym wynikiem IG-50. Zbieżność top-3 wypada podobnie do kontroli losowej. Nie rozszerzaj tego wyniku na nową kohortę zaakceptowanego IG, której w tym eksperymencie nie przeliczano. Pozostałe szczegóły puli słów i klasy docelowej są w raporcie.

### 10. Jak porównujemy wskazania ludzi i metod?

Z pierwotnych 250 par historycznie odpadły trzy bez dopasowania i 35 z inną predykcją niż adnotacja. Kontrola nowego IG usuwa 15 spośród 212 kwalifikujących się par. Wszystkie metody zestawiamy na wspólnej próbie n=197. Zachowujemy adnotacje oraz regułę pomijania dołączonych kropek. IoU mierzy wspólność zbiorów pozycji, a nie wierność predykcji.

### 11. Zgodność z zaznaczeniami ludzi na e-SNLI

Aktualne zakresy na 197 parach: LIME 28,6-30,2%, SHAP 28,4-29,6%, kontrola losowa 11,2-12,8%. Najwyższa średnia LIME102 to 30,2167%. Stare i nowe IG uzyskują identyczne średnie 21,10%, z zerowym sparowanym przedziałem zmiany. To nie dowód identyczności wektorów ani równoważności w populacji. Nie zestawiaj tych liczb jako zmiany względem wcześniejszych średnich n=212.

### 12. e-SNLI: które słowa wskazał człowiek, a które metody?

Przykład summertime/snow jest historyczną ilustracją metryki, również dla IG-50. Nie jest nową średnią z zaakceptowanych 197 par. Jeden wspólny element przy sumie trzech daje IoU 1/3. Aplikacja zachowuje historyczny eksport i dodatkowy przykład just got married.

### 13. Co zmieniamy w Integrated Gradients?

Zmieniamy po jednej merytorycznej decyzji. Historyczna walidacja sprawdzała stałe 16-128 kroków. Nowe H1 działa na tych samych 96 wejściach testowych co pierwotne H1 i checkpointach 42: siedem konfiguracji razy 96 daje 672 warunki. Każda konfiguracja ma osobną kontrolę błędu sumy, zmian wektora słów i top-k w drabinie Gaussa. 527 warunków zaakceptowano.

### 14. Historyczna diagnostyka: 50 i 128 kroków

Wykres przedstawia historyczną walidację i nie potwierdza zbieżności dla wszystkich wejść. Przejście z 50 na 128 obniżyło średni błąd w każdym zbiorze, ale mały błąd sumy nie gwarantuje stabilności słów. W nowszych kontrolach sprawdzamy obie własności oraz top-k.

### 15. Czy wybór punktu odniesienia zmienia wynik po usunięciu słów?

Tabela pokazuje końcowe kontrasty zero minus PAD po kontroli zbieżności obu wariantów. Te same zaakceptowane ID po obu stronach: SST-2 16, SNLI 22, PolEmo2 10, CDSC-E 18. Różnice comp. delete wynoszą +14,87, -24,33, +9,13 i -3,02 p.p. Wszystkie punktowe przedziały obejmują zero. Nie wnioskuj o jednym kierunku efektu baseline'u ani o reprezentatywności dla populacji.

### 16. Jak skala wyjścia i łączenie podsłów wpływają na wierność?

Nowe H1 porównuje logit i prawdopodobieństwo na własnym przecięciu akceptacji. Prawdopodobieństwo zależy również od innych klas. Zmiana skali zmienia top-20 w 8/16 SST-2, 17/22 SNLI, 13/13 PolEmo2 i 9/12 CDSC-E. Średnia podsłów ma inny mianownik dla słów z różną liczbą części; nie należy mylić jej ze stałym dzieleniem sumy po wymiarach embeddingu.

### 17. H1. Jak z wektora wkładów powstaje ranking?

Wynik po kontroli zbieżności to 68/70 zmienionych zestawów top-20, a nie historyczne 94/96. Każdy wariant ma osobno dobraną rozdzielczość na podstawie kryteriów numerycznych. Comp. jest niższe w ośmiu porównaniach średnich; trzy punktowe przedziały leżą poniżej zera. Signed-max nie zachowuje zupełności po redukcji; błąd sumy dotyczy pełnego tensora.

### 18. H2. Czy rollout jest bliżej IG niż surowa uwaga?

Nowe H2 wykorzystuje zaakceptowane logity IG: SST-2 249/244/249, SNLI 234/244/228 dla checkpointów 42/43/44. Dla każdego wejścia mierzymy zgodność surowej uwagi i rollout z tym samym rankingiem IG. Dla IG ze znakiem rollout ma wyższą średnią tylko na SNLI42. Dla modułów IG przewaga rollout w SNLI utrzymuje się we wszystkich trzech checkpointach, z punktowymi przedziałami różnic powyżej zera. Korelacje nie są oceną wierności.

### 19. H3: czy nietypowość tekstu wyjaśnia reakcję modelu?

Uczymy model kolejności słów wyłącznie na oryginalnych tekstach treningowych. Jeśli sekwencja słów staje się trudniejsza do przewidzenia po perturbacji, wynik nietypowości rośnie. Maskowanie dawało większy wzrost niż usuwanie w każdym zbiorze. Następnie na każdym wejściu porównujemy siedem metod i pytamy, czy większy wzrost nietypowości idzie w parze z większą zmianą prawdopodobieństwa. Korelacje są bliskie zera albo ujemne. Ten test nie potwierdza przewidywanego mechanizmu przy zastosowanej mierze.

### 20. Kiedy wyjaśnienie IG przechodzi kontrolę numeryczną?

A koduje parę jako jeden ciąg, a B koduje zdania osobno. IG przybliża całkę skończoną liczbą punktów. Za mała rozdzielczość może dać rozbieżność między sumą wkładów a zmianą logitu lub duże zmiany wkładów po zagęszczeniu siatki. Przykłady są ilustracyjne. Na CDSC-E do porównania weszło 246 wspólnych par, na SNLI 250.

### 21. BiLSTM B ma wyższe comp. przy obu perturbacjach

Wiersze pokazują różnicę B minus A na 250 parach SNLI i 246 parach CDSC-E. Na przykład przy maskowaniu w CDSC-E comp. wzrosło o 26,5 p.p., a suff. spadło o 34,3 p.p. Obie zmiany mają pożądany kierunek dla tej perturbacji. Przy usuwaniu suff. rośnie, czyli zachowane słowa słabiej podtrzymują predykcję B. Znaki utrzymują się na 178 parach SNLI i 184 parach CDSC-E ze zgodną przewidzianą klasą. Przedziały sparowanych różnic są w raporcie.

### 22. LIME i SHAP pokazują podobny wzorzec A/B

Na tym slajdzie patrzymy na comp. wyłącznie przy usuwaniu i na suff. wyłącznie przy maskowaniu. Dla obu metod B ma wyższe comp. i niższe suff. w tych dwóch warunkach. W tabeli jest po 250 par, ponieważ LIME i SHAP nie wymagają tej samej kontroli całkowania co IG. To porównanie na seedzie metody 101.

### 23. Koszt wyjaśnienia a wierność na SNLI

Rozdzielamy dwa pomiary. Czas dotyczy samego wyjaśnienia na 10 celowo dobranych wejściach walidacyjnych na Tesli T4. Comp. i suff. pochodzą z 250 par testowych. W pokazanym ustawieniu okluzja była najszybsza spośród trzech metod, LIME uzyskało najwyższe comp., a SHAP najniższe suff. Czasy porównujemy w obrębie tego zbioru.

### 24. Co można zrobić w aplikacji?

Pokaż dwa sposoby pracy. Dla własnego tekstu wybieramy model i liczymy predykcję oraz atrybucje na żywo. Do tego potrzeba backendu i wag modelu. Zapisane wyniki eksperymentów można przeglądać bez ponownego uruchamiania ewaluacji. Przewodnik pomaga przejść przez wszystkie zakładki.

### 25. Demonstracja aplikacji

Widoki aplikacji korzystają z historycznych eksportów: pokaż je jako demonstrację wcześniejszych eksperymentów. Nowe kontrole zbieżności, zaakceptowane kohorty oraz komplet kontrastów są w końcowym raporcie. Nie oczekuj automatycznej aktualizacji interfejsu na podstawie nowych plików wynikowych. W razie problemu z demo użyj slajdów 5, 12, 14 i 23.

### 26. H1. Wrażliwość Integrated Gradients

Końcowa ocena H1 wspiera wrażliwość na ustawienia na zaakceptowanych podzbiorach. Wybór wymiaru zmienił top-20 w 68/70 przypadków. Przedziały zero minus PAD dla comp. delete obejmują zero we wszystkich zbiorach. Akceptacja jest selektywna i szczególnie ogranicza liczebność PolEmo2, więc nie obiecujemy uniwersalnego efektu.

### 27. H2. Rollout a surowa uwaga

Końcowa ocena H2 opiera się na nowym IG i zachowuje wcześniejszy jakościowy wynik. Rozróżnij ranking ze znakiem i moduł. Nie przedstawiaj słabej korelacji jako dowodu niewierności rollout ani dużej korelacji jako dowodu wierności.

### 28. H3. Usuwanie i maskowanie słów

Wyjaśnij nietypowość jako trudniejszą do przewidzenia kolejność słów dla modelu uczonego na oryginalnych tekstach. Oddziel zmianę rankingu metod od pytania o przyczynę tej zmiany.

### 29. H4. Udział hipotezy w wyjaśnieniu NLI

Oddziel korelację udziału hipotezy po kontroli długości i klasy od interwencji perturbującej tyle samo słów. Dla nowego IG SNLI nie daje wyraźnego związku po kontroli, a CDSC-E pozostaje ujemne. Sparowane przedziały zmiany starego na nowe IG obejmują zero. Wyniki nie dowodzą przyczynowo ignorowania przesłanki.

### 30. Wnioski z nowych eksperymentów

W podsumowaniu podawaj końcowe kohorty: e-SNLI n=197, H1 68/70 wspólnie zaakceptowanych przypadków dla zmiany top-20. Pomiar równego budżetu NLI pozostaje historyczną interwencją opartą na IG-50. Rozdziel wierność, zgodność z ludźmi i poprawność numeryczną.

### 31. Granice wniosków

Najważniejsze ograniczenia: selekcja numeryczna zmienia strukturę długości i klas, ablacje dotyczą jednego checkpointu oraz małych prób, a przedziały są punktowe bez korekty wielokrotności. SST-2 train/val współdzielą zdania źródłowe; audyt nie wykazał wspólności lokalnego testu z poddrzewami oryginalnego train. e-SNLI jest warunkowe względem poprawnej predykcji i akceptacji IG.

### 32. Co zamykamy po spotkaniu 4?

Raport, kontrasty i kontrole H1/H2/e-SNLI są ukończone. Materiały pokazują wyniki oraz ich ograniczenia. Pozostaje oddanie projektu; dalsze zwiększanie akceptacji IG lub nowe treningi SST-2 to osobne rozszerzenia, których nie przedstawiamy jako wykonanych.

### 33. Pytania

Szczegółowe źródła i komendy odtwarzania są w README materiałów.
