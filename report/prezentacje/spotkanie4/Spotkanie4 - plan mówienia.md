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

### 8. Co zmienia perturbacja samej hipotezy?

W każdym segmencie wybieramy słowa według IG, a liczba zmienianych słów jest taka sama. W tabeli jest różnica między spadkiem po zmianie hipotezy a spadkiem po zmianie przesłanki. Dodatnie wartości oznaczają silniejszą reakcję na zmianę hipotezy. Porównujemy wybrane słowa przy równym budżecie, podczas gdy wcześniejszy slajd o podmianie dotyczy całej przesłanki.

### 9. Ranking słów a model widzący tylko hipotezę

Odrębna kontrola porównuje ważne słowa z rankingu IG z rankingiem współczynników modelu TF-IDF widzącego samą hipotezę. Rankingi porównujemy dla klasy przewidzianej przez Transformera. Wspólny top 3 liczymy tylko przy dostatecznej wspólnej puli. Wynik IG był zbliżony do kontroli losowej na SNLI, a na CDSC-E niższy od zakresu kontroli losowej. To opis porównania na ograniczonej puli, bez tezy o przewadze.

### 10. Jak porównujemy wskazania ludzi i metod?

Zaznaczenia ludzi dotyczą etykiety e-SNLI. Dlatego do analizy bierzemy tylko pary, na których model przewidział tę etykietę. Gdy kropka jest częścią zaznaczonego tokenu, pomijamy ją w obu zbiorach pozycji oraz w rankingu metod. IoU równe jeden oznacza identyczne zestawy pozycji, a zero brak części wspólnej. W raporcie i aplikacji są też precision i recall.

### 11. Zgodność z zaznaczeniami ludzi na e-SNLI

Zakresy LIME, SHAP i kontroli losowej obejmują seedy 101, 102 i 103. Najwyższe średnie IoU w zestawieniu ma LIME z seedem 102, 30,1%. Przedziały w raporcie dotyczą średnich poszczególnych ustawień. Wierność predykcji i zgodność z ludzkimi zaznaczeniami traktujemy jako osobne pomiary.

### 12. e-SNLI: które słowa wskazał człowiek, a które metody?

W zdaniu o lecie i śniegu człowiek wskazał summertime oraz snow. SHAP i attention rollout wybierają oba słowa. LIME i IG wskazują beach i snow, więc część wspólna ma jedno słowo, a suma trzy i IoU wynosi 1/3. Wynik z jednej pary służy objaśnieniu metryki. W aplikacji jest też druga para, na której LIME odtwarza frazę just got married.

### 13. Co zmieniamy w Integrated Gradients?

Ablacja polega na zmianie jednej opcji przy niezmienionych pozostałych. Dla każdej konfiguracji używamy tych samych przykładów i tej samej pierwotnej klasy. Średni embedding ważymy wystąpieniami tokenów treści w treningu. Średnia lub maksimum dotyczą łączenia atrybucji podsłów po przypisaniu ich do słowa. Przy zmianie logitu na prawdopodobieństwo zmienia się wielkość, którą wyjaśnia IG. Comp. i suff. zawsze mierzą różnice prawdopodobieństwa predykcji.

### 14. 128 kroków zmniejsza błąd zupełności

Oś pionowa jest logarytmiczna, bo wartości różnią się o rzędy wielkości. Błąd zupełności to bezwzględna różnica między sumą atrybucji a zmianą logitu od baseline'u do wejścia. Na wszystkich czterech zbiorach średni błąd dla 128 kroków był mniejszy niż dla 50. Na SNLI zmniejszył się z około 0,405 do 0,019 logitu, a średnie comp. i suff. przy usuwaniu 20% pozycji pozostały takie same.

### 15. Wpływ baseline'u osłabł po rozszerzeniu próby

W pilotażu wzięliśmy po dwa wejścia na klasę, w większej próbie po osiem. Większa próba zawiera wszystkie wejścia z pilotażu. Widać, że duża różnica baseline'u z pilotażu nie utrzymała się na SST-2, a na SNLI zmalała. Oba punktowe przedziały dla większej próby obejmowały zero.

### 16. Skala wyjścia i agregacja zmieniają ranking słów

Na PolEmo2.0-IN i CDSC-E po zmianie skali comp. spadło przy tym ustawieniu i przedziały dla sparowanych różnic nie obejmowały zera. Na SST-2 przejście z sumy na średnią podsłów dało większą zmianę comp. niż na SNLI. Porównanie dotyczy walidacji i jednego checkpointu na zbiór. Redukcja wymiarów embeddingu to osobna decyzja, której tu nie zmienialiśmy.

### 17. H1: redukcja embeddingu zmienia wybór słów

Dla każdego tokenu dostajemy wektor wkładów. Możemy zsumować wszystkie składowe lub wziąć tę o największej wartości bezwzględnej ze znakiem. To odrębne od późniejszego łączenia podsłów. Na teście zestaw czołowych 20% słów zmienia się w 94 z 96 wejść. Comp. przy usuwaniu 20% słów w CDSC-E spada o 33,4 p.p. Kompletność obliczamy z pełnego wektora, więc sam sposób tworzenia rankingu jej nie zmienia. Porównanie PAD z zerem daje różne wyniki w zależności od zbioru i próby.

### 18. H2: czy rollout jest bliżej IG niż surowa uwaga?

Porównujemy kolejność słów na 250 tych samych wejściach na zbiór, osobno w każdym z trzech treningów DistilBERT. Surowa uwaga to wagi od tokenu klasyfikacyjnego z ostatniej warstwy, uśrednione po głowach. Rollout składa uwagę z wszystkich warstw. Korelacja rang Spearmana mówi, czy obie metody ustawiają słowa w podobnej kolejności.

Przy IG ze znakiem na początku rankingu są słowa najsilniej wspierające przewidzianą klasę. Rollout ma niską średnią zgodność z tym rankingiem. Jest wyżej od surowej uwagi tylko w SNLI przy seedzie 42. W czterech z sześciu porównań przedziały obejmują zero. Dla SST-2 przy seedzie 44 rollout wypada wyraźnie słabiej. Gdy sortujemy po sile wkładu IG niezależnie od znaku, w SNLI rollout ma wyższą średnią korelację dla wszystkich trzech seedów. To częściowe wsparcie H2 i wynik dotyczący zgodności rankingów.

### 19. H3: czy nietypowość tekstu wyjaśnia reakcję modelu?

Uczymy model kolejności słów wyłącznie na oryginalnych tekstach treningowych. Jeśli sekwencja słów staje się trudniejsza do przewidzenia po perturbacji, wynik nietypowości rośnie. Maskowanie dawało większy wzrost niż usuwanie w każdym zbiorze. Następnie na każdym wejściu porównujemy siedem metod i pytamy, czy większy wzrost nietypowości idzie w parze z większą zmianą prawdopodobieństwa. Korelacje są bliskie zera albo ujemne. Ten test nie potwierdza przewidywanego mechanizmu przy zastosowanej mierze.

### 20. Kontrola numeryczna przed porównaniem IG

Na spotkaniu 3 pokazywaliśmy diagnostykę B na małej próbie walidacyjnej. Teraz liczymy adaptacyjne IG dla obu wariantów na tych samych parach testowych. W CDSC-E kontrolę przeszło 246 par w obu modelach, w SNLI wszystkie 250.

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

Czy wybór punktu odniesienia i sposób łączenia składowych atrybucji w obrębie embeddingu zmieniają wyjaśnienia IG? Wsparta w zakresie wrażliwości na ustawienia. Zmiana sposobu łączenia składowych atrybucji zmieniła zestaw czołowych słów w 94 z 96 wejść testowych. Efekt zmiany punktu odniesienia zależał od zbioru i próby. Wyjaśnij, że punkt odniesienia wyznacza początek ścieżki całkowania. Łączenie składowych odbywa się już po obliczeniu atrybucji i wpływa na wybór słów.

### 27. H2. Rollout a surowa uwaga

Jak silna jest zgodność rollout z IG na DistilBERT i czy rollout jest bliższy IG niż surowa uwaga? Częściowo wsparta. Zgodność rollout z IG ze znakiem była słaba. Rollout wypadał lepiej od surowej uwagi w 1 z 6 porównań. W SNLI po uszeregowaniu słów według wartości bezwzględnych IG rollout uzyskał wyższą zgodność we wszystkich trzech checkpointach. Przy IG ze znakiem kolejność odzwierciedla wsparcie przewidzianej klasy. Wartość bezwzględna uwzględnia też silne wkłady przeciwko tej klasie.

### 28. H3. Usuwanie i maskowanie słów

Czy sposób perturbacji zmienia kolejność metod i czy większa nietypowość tekstu wiąże się z silniejszą reakcją modelu? Częściowo wsparta. Usuwanie i maskowanie zmieniały kolejność metod. Maskowanie silniej zwiększało nietypowość leksykalną. Na tych samych wejściach test nie wykazał systematycznego związku większej nietypowości z silniejszą reakcją predykcji. Oddziel obserwowaną zmianę kolejności metod od mechanizmu zaproponowanego w hipotezie. Nietypowość mierzyliśmy modelem bigramowym.

### 29. H4. Udział hipotezy w wyjaśnieniu NLI

Czy w obrębie danej klasy większy udział atrybucji hipotezy wiąże się ze słabszą reakcją na podmianę przesłanki? Częściowo wsparta. Ujemna zależność wystąpiła w części konfiguracji, a wyniki różniły się między klasami. W osobnym teście przy równej liczbie zmienianych słów modele na SNLI i CDSC-E silniej reagowały na zmianę hipotezy. Pierwszy test wiąże rozkład atrybucji z reakcją na podmianę całej przesłanki. Drugi porównuje reakcję na zmianę tej samej liczby słów w obu segmentach.

### 30. Wnioski z nowych eksperymentów

Podsumuj cztery wyniki. W NLI oddziel reakcję na podmianę całej przesłanki od zmiany tej samej liczby słów w każdym segmencie. W e-SNLI przypomnij, że IoU opisuje zbieżność z zaznaczeniami ludzi. W IG oddziel dokładność całkowania od wyboru słów. Dla BiLSTM B podkreśl zależność sufficiency od perturbacji.

### 31. Granice wniosków

Podmiana może zmienić znaczenie relacji, a e-SNLI obejmuje poprawne predykcje jednego DistilBERT. Ablacje sprawdzają wrażliwość na walidacji i teście dla jednego checkpointu na zbiór. Miara H3 opisuje nietypowość leksykalną, której częścią jest obecność rzadkiego znacznika maski.

### 32. Co zamykamy po spotkaniu 4?

Zepnij cały projekt w trzech krokach: porównanie modeli na czterech zbiorach, ocena wyjaśnień z kilku perspektyw i aplikacja, w której można odtworzyć najważniejsze porównania lub sprawdzić własny tekst. Po spotkaniu pozostaje oddanie raportu końcowego.

### 33. Pytania

Szczegółowe źródła i komendy odtwarzania są w README materiałów.
