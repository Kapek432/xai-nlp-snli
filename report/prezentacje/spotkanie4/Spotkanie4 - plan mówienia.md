# Spotkanie 4 - plan mówienia

### 1. Strona tytułowa

Dziś pokazujemy, co udało się ustalić o wyjaśnieniach modeli w czterech zadaniach oraz jak te wyniki można obejrzeć w aplikacji. Do porównania predykcji ze spotkania 3 dołączamy pełną ewaluację IG dla BiLSTM A/B, wyniki podmiany przesłanki, zgodność z e-SNLI i ablacje Transformerów.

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

### 7. Większy udział hipotezy, słabsza reakcja na podmianę

Liczymy Spearmana, żeby sprawdzić, czy wyjaśnienie skupione na hipotezie pozwala oczekiwać słabszej reakcji modelu na zmianę przesłanki. Dla każdej pary mamy dwie liczby: udział atrybucji hipotezy i średni spadek po pięciu podmianach przesłanki. Spearman porównuje kolejność par według tych dwóch wielkości. Dzięki temu sprawdzamy, czy zależność ma oczekiwany kierunek, nawet jeśli spadek nie zmienia się proporcjonalnie do udziału hipotezy. Ujemny wynik oznacza, że pary z wysokim udziałem hipotezy zwykle mają mniejszy spadek. Pokaż dwa przykłady z pełnych prób. Po podziale na klasy przedziały dla sprzeczności obejmują zero. Na CDSC-E słabszą ujemną korelację miała też kontrola losowa.

### 8. Jak silnie model reaguje na zmianę każdego zdania?

Dla każdej pary ustal klasę z oryginalnej predykcji. Liczymy dwa spadki jej prawdopodobieństwa i odejmujemy spadek po zmianie przesłanki od spadku po zmianie hipotezy. Na przykład +22,5 p.p. to różnica między tymi dwoma spadkami. Budżet to 20% słów całej pary zaokrąglone w górę, z ograniczeniem do liczby dostępnych słów w krótszym segmencie. Liczba zmienianych słów jest w obu warunkach taka sama.

### 9. Czy IG i model z samą hipotezą wskazują te same słowa?

Transformer widzi oba zdania, TF-IDF tylko hipotezę. Dla tej samej klasy i tych samych dostępnych słów porównujemy top 3 według bezwzględnej atrybucji IG i bezwzględnej wagi TF-IDF. Następnie zastępujemy ranking IG losowym i powtarzamy porównanie z TF-IDF dla trzech seedów. Zbieżność w tej próbie jest na poziomie kontroli losowej lub niżej.

### 10. Jak porównujemy wskazania ludzi i metod?

Zaznaczenia ludzi dotyczą etykiety e-SNLI. Dlatego do analizy bierzemy tylko pary, na których model przewidział tę etykietę. Gdy kropka jest częścią zaznaczonego tokenu, pomijamy ją w obu zbiorach pozycji oraz w rankingu metod. IoU równe jeden oznacza identyczne zestawy pozycji, a zero brak części wspólnej. W raporcie i aplikacji są też precision i recall.

### 11. Zgodność z zaznaczeniami ludzi na e-SNLI

Zakresy LIME, SHAP i kontroli losowej obejmują seedy 101, 102 i 103. Najwyższe średnie IoU w zestawieniu ma LIME z seedem 102, 30,1%. Przedziały w raporcie dotyczą średnich poszczególnych ustawień. Wierność predykcji i zgodność z ludzkimi zaznaczeniami traktujemy jako osobne pomiary.

### 12. e-SNLI: które słowa wskazał człowiek, a które metody?

W zdaniu o lecie i śniegu człowiek wskazał summertime oraz snow. SHAP i attention rollout wybierają oba słowa. LIME i IG wskazują beach i snow, więc część wspólna ma jedno słowo, a suma trzy i IoU wynosi 1/3. Wynik z jednej pary służy objaśnieniu metryki. W aplikacji jest też druga para, na której LIME odtwarza frazę just got married.

### 13. Co zmieniamy w Integrated Gradients?

Zacznij od punktu odniesienia i rzeczywistego wejścia. Skala wyjścia wybiera wynik klasy, którego zmiany śledzimy. Kroki określają, w ilu punktach na ścieżce liczymy gradient. Po obliczeniu wkładów łączymy części tego samego słowa. Każda ablacja zmienia tylko jedną decyzję.

### 14. 128 kroków zmniejsza błąd zupełności

Oś pionowa jest logarytmiczna, bo wartości różnią się o rzędy wielkości. Błąd zupełności to bezwzględna różnica między sumą atrybucji a zmianą logitu od baseline'u do wejścia. Na wszystkich czterech zbiorach średni błąd dla 128 kroków był mniejszy niż dla 50. Na SNLI zmniejszył się z około 0,405 do 0,019 logitu, a średnie comp. i suff. przy usuwaniu 20% pozycji pozostały takie same.

### 15. Czy wybór punktu odniesienia zmienia wynik po usunięciu słów?

Podkreśl, że zmieniamy punkt startowy IG. Potem usuwamy słowa wybrane z każdego rankingu i porównujemy dwa spadki prawdopodobieństwa. Minus oznacza mniejszy spadek po usunięciu słów wybranych przez IG z zerem. Po dołączeniu przykładów efekt na SST-2 był bliski zeru, a na SNLI osłabł. To rozszerzenie tej samej próby walidacyjnej.

### 16. Jak skala wyjścia i łączenie podsłów wpływają na wierność?

Logit jest surowym wynikiem jednej klasy. Prawdopodobieństwo uwzględnia też konkurencję pozostałych klas. W drugim eksperymencie zmieniamy sposób liczenia wyniku dla słowa z kilku podsłów. Przy zmianie rankingu test usuwania może objąć inny zestaw słów. Około 0 p.p. na SNLI dotyczy średniego comp., a nie identyczności rankingów.

### 17. H1. Jak z wektora wkładów powstaje ranking?

Pokaż, jak dodatnie i ujemne wkłady mogą się znosić w sumie. Najsilniejsza składowa zachowuje swój znak i może zmienić pozycję tokenu. To operacja po wymiarach jednego tokenu. Na poprzednim slajdzie łączyliśmy wkłady różnych podsłów. Błąd zupełności liczymy z pełnych wkładów przed budową rankingu.

### 18. H2. Czy rollout jest bliżej IG niż surowa uwaga?

Najpierw objaśnij trzy rankingi. Surowa uwaga korzysta z wag ostatniej warstwy od tokenu klasyfikacyjnego. Rollout śledzi przepływ uwagi przez warstwy. Dla każdego wejścia liczymy dwie korelacje rang z IG, a potem uśredniamy je dla danego checkpointu. Zgodność rankingów i wierność po perturbacji są dwoma różnymi pomiarami.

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

Pokaż nowe zakładki: Artefakty NLI, Zgodność e-SNLI i Ablacje. Porównaj reakcję na podmianę według klasy, przełącz parę e-SNLI i wybrane metody, a potem porównaj 50 i 128 kroków IG. W zakładce Wierność pokaż tabelę kosztu dla SNLI. W razie problemu z demo użyj slajdów 5, 12, 14 i 23.

### 26. H1. Wrażliwość Integrated Gradients

Przypomnij przykład z trzema składowymi atrybucji. Zmiana sposobu ich łączenia często zmieniała słowa wybrane do testu. Efekt zmiany punktu odniesienia osłabł po powiększeniu próby walidacyjnej.

### 27. H2. Rollout a surowa uwaga

Powiedz, że porównujemy kolejność słów. IG ze znakiem premiuje wkłady wspierające klasę, a wartość bezwzględna uwzględnia także silne wkłady przeciwko niej. Wniosek o przewadze rollout zależy od wyboru rankingu.

### 28. H3. Usuwanie i maskowanie słów

Wyjaśnij nietypowość jako trudniejszą do przewidzenia kolejność słów dla modelu uczonego na oryginalnych tekstach. Oddziel zmianę rankingu metod od pytania o przyczynę tej zmiany.

### 29. H4. Udział hipotezy w wyjaśnieniu NLI

Pierwszy test porównuje udział atrybucji hipotezy z reakcją na podmianę całej przesłanki. Drugi mierzy reakcję na zmianę tej samej liczby słów w obu zdaniach. Zaznacz, że to dwa różne pomiary.

### 30. Wnioski z nowych eksperymentów

Podsumuj cztery wyniki. W NLI oddziel reakcję na podmianę całej przesłanki od zmiany tej samej liczby słów w każdym segmencie. W e-SNLI przypomnij, że IoU opisuje zbieżność z zaznaczeniami ludzi. W IG oddziel dokładność całkowania od wyboru słów. Dla BiLSTM B podkreśl zależność sufficiency od perturbacji.

### 31. Granice wniosków

Podmiana może zmienić znaczenie relacji, a e-SNLI obejmuje poprawne predykcje jednego DistilBERT. Ablacje sprawdzają wrażliwość na walidacji i teście dla jednego checkpointu na zbiór. Miara H3 opisuje nietypowość leksykalną, której częścią jest obecność rzadkiego znacznika maski.

### 32. Co zamykamy po spotkaniu 4?

Zepnij cały projekt w trzech krokach: porównanie modeli na czterech zbiorach, ocena wyjaśnień z kilku perspektyw i aplikacja, w której można odtworzyć najważniejsze porównania lub sprawdzić własny tekst. Po spotkaniu pozostaje oddanie raportu końcowego.

### 33. Pytania

Szczegółowe źródła i komendy odtwarzania są w README materiałów.
