# Spotkanie 4 - plan mówienia

Materiał do 32 slajdów. Scenariusz demonstracji jest przy slajdzie 25. W rozmowie o wynikach rozróżniamy pary testowe, wejścia walidacyjne i przypadki model-wejście.

### 1. Strona tytułowa

Dziś pokazujemy, co udało się ustalić o wyjaśnieniach modeli w czterech zadaniach oraz jak te wyniki można obejrzeć w aplikacji. Do porównania predykcji ze spotkania 3 dołączamy pełną ewaluację IG dla BiLSTM A/B, wyniki podmiany przesłanki, zgodność z e-SNLI i ablacje Transformerów.

### 2. Plan prezentacji

Najpierw przypomnimy zakres i punkt odniesienia, następnie przejdziemy od wierności i kosztu metod do interpretacji wyników NLI. Na końcu pokażemy, jak odtworzyć najważniejsze porównania w aplikacji.

### 3. Cztery pytania badawcze

W RQ1 wierność oznacza zmianę predykcji po interwencji na słowach. W RQ2 sprawdzamy obliczenia atrybucji. RQ3 dotyczy użycia przesłanki w zadaniu NLI, w którym model rozróżnia wynikanie, sprzeczność i neutralność. RQ4 porównuje, czy podobne wzorce obserwujemy w polskich i angielskich zadaniach.

### 4. Na ilu wejściach liczymy wyniki?

Cztery liczby w pierwszym wierszu odpowiadają kolejno SST-2, SNLI, PolEmo2.0-IN i CDSC-E. Próby w pozostałych wierszach mają inny cel. W IG BiLSTM dwa warianty na 250 parach dają 500 przypadków model-wejście na zbiór. W ablacji 12 klas łącznie w czterech zadaniach razy osiem wejść daje 96.

### 5. Transformery mają wyższe testowe macro-F1

Słupki pokazują średnie macro-F1 z trzech treningów, a kreski odchylenia standardowe. Przy macro-F1 każda klasa ma taką samą wagę, co jest istotne np. w CDSC-E z dominującą klasą neutralną. Najwyższy wynik BiLSTM w każdym zbiorze podajemy opisowo, po obejrzeniu wszystkich raportowanych wariantów. Różnica względem Transformera wynosi od 5,89 do 9,80 p.p.

### 6. Dwie miary wierności wyjaśnień

W comprehensiveness wyłączamy wskazane słowa i mierzymy spadek prawdopodobieństwa klasy. W sufficiency zostawiamy wskazane słowa i wyłączamy resztę. Ujemna różnica jest możliwa, gdy po interwencji model przypisze pierwotnej klasie większe prawdopodobieństwo. Strategia „maskowanie” zastępuje słowa znacznikiem modelu, a „usuwanie” skraca tekst.

### 7. LIME najczęściej prowadzi w comprehensiveness

72 ustawienia to iloczyn czterech zbiorów, dwóch strategii, trzech seedów treningu i trzech seedów metod losowych. LIME uzyskało najwyższą średnią comp. w 65 ustawieniach przy 20%. To opis powtarzalności lidera średniej na wspólnych wejściach. W PolEmo2.0-IN dla suff. po przejściu na maskowanie częściej prowadzi IG, choć przy usuwaniu prowadziło SHAP.

### 8. Wierność na SNLI w zależności od progu

Na osi poziomej jest odsetek najwyżej ocenionych słów, a na osi pionowej różnica prawdopodobieństwa w punktach procentowych. Lewy panel czytamy od najwyższych wartości, prawy od najniższych. Pasma pokazują przedziały punktowe dla konkretnego progu i checkpointu. Dla 20% LIME ma comp. około 92 p.p., a SHAP niższe suff. około 7,8 p.p.

### 9. Koszt wyjaśnienia a wierność na SNLI

Rozdzielamy dwa pomiary. Czas dotyczy samego wyjaśnienia na 10 celowo dobranych wejściach walidacyjnych na Tesli T4. Comp. i suff. pochodzą z 250 par testowych. W pokazanym ustawieniu okluzja była najszybsza spośród trzech metod, LIME uzyskało najwyższe comp., a SHAP najniższe suff. Czasy porównujemy w obrębie tego zbioru.

### 10. BiLSTM A i B inaczej kodują parę zdań

A przepuszcza przez BiLSTM wspólny ciąg. B buduje dwie osobne reprezentacje za pomocą tego samego enkodera. Głowica dostaje oba wektory, aby zachować informacje o każdym zdaniu, oraz ich różnicę i iloczyn, aby ułatwić porównanie. Hiperparametry wybrano osobno w tym samym budżecie. Zestawienie dotyczy dwóch wytrenowanych wariantów fastText z seedem 42.

### 11. Kontrola numeryczna przed porównaniem IG

Punkty Gaussa-Legendre'a są węzłami całkowania wzdłuż drogi od baseline'u PAD do wejścia. Sprawdzamy, czy suma surowych atrybucji odtwarza zmianę logitu i czy atrybucje stabilizują się po zwiększeniu liczby punktów. Na CDSC-E cztery przypadki A nie przeszły kontroli numerycznej. W porównaniu pozostaje 246 par ze wspólnym zaakceptowanym wynikiem.

### 12. BiLSTM B ma wyższe comp. przy obu perturbacjach

Wiersze pokazują różnicę B minus A na 250 parach SNLI i 246 parach CDSC-E. Na przykład przy maskowaniu w CDSC-E comp. wzrosło o 26,5 p.p., a suff. spadło o 34,3 p.p. Obie zmiany mają pożądany kierunek dla tej perturbacji. Przy usuwaniu suff. rośnie, czyli zachowane słowa słabiej podtrzymują predykcję B. Znaki utrzymują się na 178 parach SNLI i 184 parach CDSC-E ze zgodną przewidzianą klasą. Przedziały sparowanych różnic są w raporcie.

### 13. LIME i SHAP pokazują podobny wzorzec A/B

Na tym slajdzie patrzymy na comp. wyłącznie przy usuwaniu i na suff. wyłącznie przy maskowaniu. Dla obu metod B ma wyższe comp. i niższe suff. w tych dwóch warunkach. W tabeli jest po 250 par, ponieważ LIME i SHAP nie wymagają tej samej kontroli całkowania co IG. To porównanie na seedzie metody 101.

### 14. Jak mierzymy reakcję na podmianę przesłanki?

Dla każdej oryginalnej pary wybieramy klasę przewidzianą przez model i śledzimy jej prawdopodobieństwo po pięciu podmianach. Wszystkie modele dostają te same podmiany. Różnica to prawdopodobieństwo przed podmianą minus średnia po podmianach. Podmiana może zmienić prawidłową relację semantyczną, dlatego mierzymy reakcję modelu i nie wyliczamy accuracy po podmianie.

### 15. Reakcja na podmianę zależy od klasy

Porównujemy klasy rzeczywiste w ramach każdego zbioru. Przy seedzie 42 najmniejszy spadek w SNLI przypada na sprzeczność, około 15,0 p.p., a w CDSC-E na neutralność, około 4,1 p.p. Ten porządek najniższych wyników utrzymał się przy seedach 43 i 44. Grupa sprzeczności CDSC-E ma tylko 16 par, co widać po szerokim przedziale.

### 16. Udział hipotezy a reakcja modelu

a_i to atrybucja pojedynczego wystąpienia słowa. W liczniku sumujemy jej wartość bezwzględną dla hipotezy, w mianowniku dla obu zdań. Ujemna korelacja Spearmana oznacza, że wejścia z większym M_H zwykle miały słabszą reakcję na podmianę. Dla LIME na SNLI i okluzji na CDSC-E zależność zbiorcza była ujemna również przy pozostałych seedach treningu. Po podziale na klasy przedziały dla sprzeczności obejmują zero. Na CDSC-E słabszą ujemną korelację miała też kontrola losowa.

### 17. Ranking słów a model widzący tylko hipotezę

Odrębna kontrola porównuje ważne słowa z rankingu IG z rankingiem współczynników modelu TF-IDF widzącego samą hipotezę. Rankingi porównujemy dla klasy przewidzianej przez Transformera. Wspólny top 3 liczymy tylko przy dostatecznej wspólnej puli. Wynik IG był zbliżony do kontroli losowej na SNLI, a na CDSC-E niższy od zakresu kontroli losowej. To opis porównania na ograniczonej puli, bez tezy o przewadze.

### 18. Jak porównujemy wskazania ludzi i metod?

Zaznaczenia ludzi dotyczą etykiety e-SNLI. Dlatego do analizy bierzemy tylko pary, na których model przewidział tę etykietę. Gdy kropka jest częścią zaznaczonego tokenu, pomijamy ją w obu zbiorach pozycji oraz w rankingu metod. IoU równe jeden oznacza identyczne zestawy pozycji, a zero brak części wspólnej. W raporcie i aplikacji są też precision i recall.

### 19. Zgodność z zaznaczeniami ludzi na e-SNLI

Zakresy LIME, SHAP i kontroli losowej obejmują seedy 101, 102 i 103. Najwyższe średnie IoU w zestawieniu ma LIME z seedem 102, 30,1%. Przedziały w raporcie dotyczą średnich poszczególnych ustawień. Wierność predykcji i zgodność z ludzkimi zaznaczeniami traktujemy jako osobne pomiary.

### 20. e-SNLI: które słowa wskazał człowiek, a które metody?

W zdaniu o lecie i śniegu człowiek wskazał summertime oraz snow. SHAP i attention rollout wybierają oba słowa. LIME i IG wskazują beach i snow, więc część wspólna ma jedno słowo, a suma trzy i IoU wynosi 1/3. Wynik z jednej pary służy objaśnieniu metryki. W aplikacji jest też druga para, na której LIME odtwarza frazę just got married.

### 21. Co zmieniamy w Integrated Gradients?

Ablacja polega na zmianie jednej opcji przy niezmienionych pozostałych. Dla każdej konfiguracji używamy tych samych przykładów i tej samej pierwotnej klasy. Średni embedding ważymy wystąpieniami tokenów treści w treningu. Średnia lub maksimum dotyczą łączenia atrybucji podsłów po przypisaniu ich do słowa. Przy zmianie logitu na prawdopodobieństwo zmienia się wielkość, którą wyjaśnia IG. Comp. i suff. zawsze mierzą różnice prawdopodobieństwa predykcji.

### 22. 128 kroków zmniejsza błąd zupełności

Oś pionowa jest logarytmiczna, bo wartości różnią się o rzędy wielkości. Błąd zupełności to bezwzględna różnica między sumą atrybucji a zmianą logitu od baseline'u do wejścia. Na wszystkich czterech zbiorach średni błąd dla 128 kroków był mniejszy niż dla 50. Na SNLI zmniejszył się z około 0,405 do 0,019 logitu, a średnie comp. i suff. przy usuwaniu 20% pozycji pozostały takie same.

### 23. Wpływ baseline'u osłabł po rozszerzeniu próby

W pilotażu wzięliśmy po dwa wejścia na klasę, w większej próbie po osiem. Większa próba zawiera wszystkie wejścia z pilotażu. Widać, że duża różnica baseline'u z pilotażu nie utrzymała się na SST-2, a na SNLI zmalała. Oba punktowe przedziały dla większej próby obejmowały zero.

### 24. Skala wyjścia i agregacja zmieniają ranking słów

Na PolEmo2.0-IN i CDSC-E po zmianie skali comp. spadło przy tym ustawieniu i przedziały dla sparowanych różnic nie obejmowały zera. Na SST-2 przejście z sumy na średnią podsłów dało większą zmianę comp. niż na SNLI. Porównanie dotyczy walidacji i jednego checkpointu na zbiór. Redukcja wymiarów embeddingu to osobna decyzja, której tu nie zmienialiśmy.

### 25. Demonstracja aplikacji

Przed spotkaniem otwórz Wierność, Artefakty NLI, Zgodność e-SNLI i Ablacje. W Wierności wybierz SNLI, seedy 42/101, przełącz usuwanie i maskowanie i pokaż tabelę czasu. W Artefaktach porównaj rozkład reakcji według klasy. W e-SNLI pokaż przykład o lecie i śniegu, a w Ablacjach wykres liczby kroków. Jeśli aplikacja będzie niedostępna, slajdy 7-9, 15, 20 i 22 pokazują wyniki do omówienia.

### 26. Odpowiedzi na pytania badawcze

RQ1 i RQ4 podsumowujemy przez wspólne wzorce i różnice między zadaniami. Dla RQ2 wskazujemy dwa poziomy kontroli: poprawność obliczeń i akceptację wyników na konkretnych wejściach. Dla RQ3 używamy kilku pomiarów, ponieważ sam udział hipotezy ani sam ranking słów nie wystarczają do ustalenia, jak model korzysta z przesłanki.

### 27. Granice wniosków

Podmiana może zmienić znaczenie relacji, a e-SNLI obejmuje poprawne predykcje jednego DistilBERT. Ablacje sprawdzają wrażliwość na walidacji i teście dla jednego checkpointu na zbiór. Miara H3 opisuje nietypowość leksykalną, której częścią jest obecność rzadkiego znacznika maski.

### 28. H2: czy rollout jest bliżej IG niż surowa uwaga?

Porównujemy kolejność słów na 250 tych samych wejściach na zbiór, osobno w każdym z trzech treningów DistilBERT. Surowa uwaga to wagi od tokenu klasyfikacyjnego z ostatniej warstwy, uśrednione po głowach. Rollout składa uwagę z wszystkich warstw. Korelacja rang Spearmana mówi, czy obie metody ustawiają słowa w podobnej kolejności.

Przy IG ze znakiem na początku rankingu są słowa najsilniej wspierające przewidzianą klasę. Rollout ma niską średnią zgodność z tym rankingiem. Jest wyżej od surowej uwagi tylko w SNLI przy seedzie 42. W czterech z sześciu porównań przedziały obejmują zero. Dla SST-2 przy seedzie 44 rollout wypada wyraźnie słabiej. Gdy sortujemy po sile wkładu IG niezależnie od znaku, w SNLI rollout ma wyższą średnią korelację dla wszystkich trzech seedów. To częściowe wsparcie H2 i wynik dotyczący zgodności rankingów.

### 29. H3: czy nietypowość tekstu wyjaśnia reakcję modelu?

Uczymy model kolejności słów wyłącznie na oryginalnych tekstach treningowych. Jeśli sekwencja słów staje się trudniejsza do przewidzenia po perturbacji, wynik nietypowości rośnie. Maskowanie dawało większy wzrost niż usuwanie w każdym zbiorze. Następnie na każdym wejściu porównujemy siedem metod i pytamy, czy większy wzrost nietypowości idzie w parze z większą zmianą prawdopodobieństwa. Korelacje są bliskie zera albo ujemne. Ten test nie potwierdza przewidywanego mechanizmu przy zastosowanej mierze.

### 30. Co zmienia perturbacja samej hipotezy?

W każdym segmencie wybieramy słowa według IG, a liczba zmienianych słów jest taka sama. W tabeli jest różnica między spadkiem po zmianie hipotezy a spadkiem po zmianie przesłanki. Dodatnie wartości oznaczają silniejszą reakcję na zmianę hipotezy. Porównujemy wybrane słowa przy równym budżecie, podczas gdy wcześniejszy slajd o podmianie dotyczy całej przesłanki.

### 31. H1: redukcja embeddingu zmienia wybór słów

Dla każdego tokenu dostajemy wektor wkładów. Możemy zsumować wszystkie składowe lub wziąć tę o największej wartości bezwzględnej ze znakiem. To odrębne od późniejszego łączenia podsłów. Na teście zestaw czołowych 20% słów zmienia się w 94 z 96 wejść. Comp. przy usuwaniu 20% słów w CDSC-E spada o 33,4 p.p. Kompletność obliczamy z pełnego wektora, więc sam sposób tworzenia rankingu jej nie zmienia. Porównanie PAD z zerem daje różne wyniki w zależności od zbioru i próby.

### 32. Pytania

W pytaniach można wrócić do tabeli prób na slajdzie 4, do definicji comp. i suff. na slajdzie 6 albo do przykładu e-SNLI na slajdzie 20. Szczegółowe źródła i komendy odtwarzania są w README materiałów.
