# Spotkanie 4 - plan mówienia

### 1. Strona tytułowa

Pokażemy końcowe wyniki po sprawdzeniu, czy wyjaśnienia Integrated Gradients (IG) stabilizują się, gdy zwiększamy dokładność obliczeń. Najpierw sprawdziliśmy, czy zmiana ustawień IG zmienia to, które słowa metoda uznaje za najważniejsze (H1). Przetestowaliśmy siedem ustawień na 96 przykładach. Kryteria zbieżności spełniło 527 z 672 kombinacji przykładu i ustawienia.

Po tej kontroli wróciliśmy do trzech pytań. Czy attention rollout wskazuje słowa bardziej podobnie do IG niż surowa uwaga (H2)? Jak często metody wskazują te same słowa co ludzie w e-SNLI? I czy model słabiej reaguje na podmianę przesłanki, gdy wyjaśnienie skupia się na hipotezie, nawet po uwzględnieniu długości obu zdań i klasy (H4)? W każdym porównaniu korzystamy z tych samych przykładów po obu stronach, wybierając te, dla których IG przeszło odpowiednią kontrolę. Wcześniejsze wyniki podmiany przesłanki i porównań BiLSTM oraz pomiary czasu oznaczamy osobno.

### 2. Plan prezentacji

Zacznę od nowych analiz. Potem pokażę, jak z wyników projektu można korzystać w aplikacji, i zbiorę główne wnioski.

### 3. Co sprawdziliśmy od spotkania 3?

Jednym zdaniem przypomnij, że na spotkaniu 3 pokazaliśmy jakość modeli oraz wierność ich wyjaśnień. Zacznij od podmiany przesłanki. Potem pokaż zgodność z e-SNLI, wrażliwość metod na ustawienia, porównanie A/B na teście i koszt wyjaśnień.

### 4. Jak mierzymy reakcję na podmianę przesłanki?

Dla każdej oryginalnej pary wybieramy klasę przewidzianą przez model i śledzimy jej prawdopodobieństwo po pięciu podmianach. Wszystkie modele dostają te same podmiany. Różnica to prawdopodobieństwo przed podmianą minus średnia po podmianach. Podmiana może zmienić prawidłową relację semantyczną, dlatego mierzymy reakcję modelu i nie wyliczamy accuracy po podmianie.

### 5. Reakcja na podmianę zależy od klasy

Na wykresie po lewej mamy DistilBERT na SNLI, a po prawej HerBERT na CDSC-E. W obu przypadkach zostawiamy hipotezę i podmieniamy przesłankę. Im wyższy słupek, tym bardziej średnio spada prawdopodobieństwo klasy, którą model przewidział dla oryginalnej pary. Pary grupujemy według ich rzeczywistej etykiety, więc słupek „Sprzeczność” dotyczy wszystkich par oznaczonych jako sprzeczne, także tych, które model sklasyfikował inaczej.

Na SNLI widać dużą różnicę między klasami. Przy sprzeczności spadek to średnio 15 p.p., a przy neutralności i wynikaniu około 66 i 77 p.p. Na CDSC-E najsłabszą reakcję widzimy dla neutralności, około 4 p.p. Dla wynikania i sprzeczności spadki są dużo większe, około 76 i 84 p.p. W tej ostatniej grupie mamy tylko 16 par, więc przedział wokół średniej jest szeroki i trudno rozstrzygnąć, czy reakcja jest silniejsza niż przy wynikaniu.

**Wniosek.** Wrażliwość na podmianę przesłanki zależy od klasy, a grupa z najsłabszą reakcją jest inna w obu badanych konfiguracjach. Ten sam wzorzec najsłabszej reakcji powtórzył się we wszystkich trzech treningach. Mały spadek mówi, że konkretne podmiany słabo zmieniły prawdopodobieństwo pierwotnej predykcji. Żeby sprawdzić, czy wiąże się to z większym naciskiem na hipotezę, na następnym slajdzie mierzymy, ile atrybucji przypada na każde z dwóch zdań.

### 6. Ile atrybucji przypada na hipotezę?

Na poprzednim slajdzie zmienialiśmy przesłankę i patrzyliśmy, jak reaguje model. Teraz sprawdzamy, na które z dwóch zdań kładzie większy nacisk samo wyjaśnienie. Pytanie za H4 jest takie. Czy w parach, w których metoda XAI przypisuje większą część ważności słowom hipotezy, podmiana przesłanki powoduje mniejszy spadek prawdopodobieństwa pierwotnej klasy?

Metoda przypisuje każdemu słowu pewną wartość, którą nazywamy atrybucją. Bierzemy wartości bezwzględne, bo interesuje nas siła wkładu słowa w wyjaśnieniu, niezależnie od tego, czy wspiera ono daną klasę, czy działa przeciw niej. Dzięki temu wkłady dodatnie i ujemne się nie znoszą. Dodajemy te wartości osobno dla obu zdań. Jeśli w hipotezie suma wynosi 6, a w przesłance 4, to na hipotezę przypada 6 z 10 jednostek, czyli 60% całej ważności przypisanej przez metodę.

Dla każdej pary mamy więc dwie liczby. Pierwsza mówi, jaką część ważności metoda XAI przypisała hipotezie. Druga mówi, o ile spadło prawdopodobieństwo po podmianie przesłanki. Na następnym slajdzie sprawdzamy, czy większemu udziałowi hipotezy zwykle towarzyszy mniejszy spadek, z uwzględnieniem długości obu zdań i klasy.

### 7. Czy większy udział hipotezy wiąże się z mniejszym spadkiem?

Dla każdej pary mamy dwie liczby z poprzednich slajdów. Pierwsza mówi, ile ważności metoda XAI przypisała hipotezie. Druga mówi, o ile po podmianie przesłanki spadło prawdopodobieństwo klasy wybranej przez model dla oryginalnej pary. Chcemy sprawdzić, czy pary z większą wartością pierwszej liczby mają zwykle mniejszą wartość drugiej.

Używamy korelacji rang Spearmana, bo pytamy o kolejność par. Porządkujemy je raz według udziału hipotezy, a drugi raz według wielkości spadku. Korelacja jest częściowa, bo przed porównaniem tych dwóch rankingów uwzględniamy liczbę widocznych słów w obu zdaniach i rzeczywistą klasę pary. Dłuższa hipoteza ma więcej słów, które mogą zebrać ważność, a na poprzednim wykresie widzieliśmy, że klasy różnią się reakcją na podmianę. Ujemny wynik oznacza, że po uwzględnieniu tych czynników większemu udziałowi hipotezy zwykle towarzyszy mniejszy spadek. Wynik bliski zeru oznacza, że w badanych parach ten wzorzec jest słabo widoczny.

Dla LIME na SNLI i okluzji na CDSC-E zależność ma oczekiwany ujemny kierunek, odpowiednio -0,33 i -0,44. Dla IG po kontroli zbieżności na SNLI mamy -0,03, a przedział obejmuje zero. Na CDSC-E wynik to -0,18, a cały przedział jest ujemny. Wniosek jest ostrożny. Wzorzec widać w części konfiguracji i dotyczy on związku między wyjaśnieniem a reakcją modelu. Następnie sprawdzimy bezpośrednio, co się dzieje, gdy zmienimy wybrane słowa w każdym zdaniu.

### 8. Które zdanie mocniej wpływa na predykcję po zmianie słów?

Tym razem nie podmieniamy całego zdania. Dla każdej pary IG nadaje słowom wartości, a my osobno w każdym zdaniu wybieramy te z najwyższą atrybucją dla pierwotnej predykcji. Robimy dwie wersje wejścia. W pierwszej zmieniamy wybrane słowa w przesłance, a hipotezę zostawiamy w całości. W drugiej zmieniamy słowa w hipotezie i zostawiamy przesłankę. Powtarzamy to dla usuwania oraz maskowania, czyli zastąpienia słów znacznikiem maski modelu.

Zmieniamy taką samą liczbę słów w obu wersjach. Liczymy 20% widocznych słów całej pary, zaokrąglamy w górę i ograniczamy tę liczbę do długości krótszego zdania. Przykładowo dla 12 słów w przesłance i 8 w hipotezie zmieniamy cztery słowa w jednym zdaniu na raz. W każdej wersji śledzimy prawdopodobieństwo tej samej klasy, czyli tej wybranej przez model przed zmianą.

Na SNLI po usunięciu słów przesłanki prawdopodobieństwo tej klasy spadło średnio o 26,7 p.p., a po usunięciu słów hipotezy o 49,2 p.p. Te 22,5 p.p. to różnica między dwoma spadkami. W każdym wierszu większy spadek daje zmiana słów hipotezy. Wniosek dotyczy wybranych słów i obu sposobów ich zmiany przy równej liczbie słów. W tym eksperymencie użyliśmy wcześniejszych rankingów IG z 50 kroków.

### 9. Czy IG wyróżnia te same słowa co model bez przesłanki?

TF-IDF z regresją logistyczną jest tu punktem odniesienia, bo dostaje wyłącznie hipotezę. Może nauczyć się, że pewne słowa w samej hipotezie często towarzyszą jednej klasie, nawet gdy nie widzi przesłanki. Pytamy, czy IG dla Transformera, który czyta oba zdania, także wyróżnia te słowa. To porównanie dwóch rankingów na potrzeby diagnostyki artefaktów NLI.

Dla klasy wybranej przez Transformer bierzemy po trzy różne słowa z tej samej puli hipotezy. W jednym rankingu liczy się bezwzględna atrybucja IG, w drugim bezwzględna waga regresji dla tej klasy. Jeśli wspólne są dwa słowa, wynik dla pary wynosi dwie trzecie. Na SNLI średnie pokrycie to 53,2%, czyli górna granica wyników kontroli losowej. Na CDSC-E 36,2% wypada poniżej zakresu losowego. Ten test nie daje wyraźnego sygnału, że IG wskazuje te same trzy słowa co TF-IDF częściej niż ranking losowy. Wynik zależy też od liczby dostępnych słów, dlatego kontrolę losową czytamy osobno dla każdego zbioru.

Jeśli chodzi o jakość predykcji, na oryginalnych 250 parach każdego zbioru TF-IDF z samą hipotezą ma accuracy 62,0% na SNLI i 74,0% na CDSC-E. Transformer widzący oba zdania osiąga odpowiednio 85,6% i 92,0%. To pokazuje, ile decyzji model kontrolny trafia bez przesłanki i ile trafia Transformer z pełną parą. Tabela pokrycia słów odpowiada na osobne pytanie i korzysta tylko z par, na których dało się porównać rankingi.

### 10. Jak porównujemy wskazania ludzi i metod?

W e-SNLI ludzie zaznaczali słowa, które pomagały im uzasadnić etykietę pary zdań. Chcemy zobaczyć, ile z tych samych miejsc wskazują metody XAI dla DistilBERT. Zaczynamy od 250 par z testu SNLI. Dla trzech nie znaleźliśmy dokładnego dopasowania w e-SNLI, a w 35 model przewidział inną klasę niż ta, której dotyczyły zaznaczenia. Z 212 pozostałych par kolejne 15 odpadło po kontroli zbieżności IG. Dzięki temu wszystkie metody porównujemy na tych samych 197 parach.

Z rankingu każdej metody wybieramy 20% najwyżej ocenionych pozycji w parze. Jeśli człowiek zaznaczył słowo razem z końcową kropką, porównujemy samo słowo. Zgodność mierzymy przez IoU. Liczymy, ile pozycji wskazały obie strony, i dzielimy przez liczbę pozycji wskazanych przez którąkolwiek z nich. To odpowiada na pytanie o podobieństwo do ludzkich zaznaczeń. Wierność modelowi sprawdzamy osobno, obserwując zmianę predykcji po zmianie wejścia.

### 11. Zgodność z zaznaczeniami ludzi na e-SNLI

Najpierw spójrzmy na punkt odniesienia. Gdy wybieramy słowa losowo, średnie IoU wynosi od 11 do 13%. LIME i SHAP dochodzą do około 30%, a okluzja osiąga 29,5%. Zakresy na slajdzie pokazują wyniki dla różnych seedów danej metody. Najwyższa średnia to 30,2% dla LIME z seedem 102, ale czołowe wyniki są blisko siebie. Około 30% IoU oznacza, że wspólne pozycje stanowią średnio około trzech dziesiątych wszystkich pozycji wskazanych przez co najmniej jedną stronę.

Wcześniejszy i przeliczony wariant IG dały po 21,1% na tych samych 197 parach. Po przeliczeniu nie zmienił się wynik tej konkretnej miary. Wartości przypisane poszczególnym słowom mogą się przy tym różnić. Na następnym slajdzie pokażemy, jak z zaznaczeń jednej pary powstaje taki wynik.

### 12. e-SNLI: które słowa wskazał człowiek, a które metody?

Przesłanka opisuje nadmorski pomost latem, a hipoteza mówi o ścieżce pokrytej śniegiem. Dla tej pary oznaczonej jako sprzeczność człowiek zaznaczył „summertime” i „snow”. SHAP i attention rollout wskazały dokładnie te same miejsca, więc mają tu 100% IoU. LIME i IG wybrały „beach” i „snow”. Z człowiekiem zgadza się tylko „snow”, a łącznie mamy trzy różne zaznaczone pozycje. Stąd jedna trzecia, czyli 33,3% IoU.

To pojedynczy przykład z wcześniejszych wyników, z IG liczonym w 50 krokach. Na nim widać, jak miara reaguje na zamianę jednego słowa i dlaczego kolejność metod na jednej parze może być inna niż w tabeli średnich.

### 13. Co zmieniamy w Integrated Gradients?

Integrated Gradients zaczyna od punktu odniesienia i stopniowo przechodzi do rzeczywistej reprezentacji tekstu. Po drodze sprawdza, jak wynik wybranej klasy reaguje na zmiany wejścia. Na tej podstawie przypisuje wkład tokenom. Sprawdzamy, czy zmiana ustawień tego obliczenia prowadzi do wskazania innych ważnych słów.

Możemy zmienić punkt startowy, na przykład zacząć od embeddingu tokenu PAD albo od wektora zerowego. Możemy śledzić surowy wynik klasy, czyli logit, albo jej prawdopodobieństwo. Jeśli tokenizer podzielił słowo na części, musimy też zdecydować, jak połączyć ich wkłady w jedną ocenę. Żeby wiedzieć, której decyzji dotyczy obserwowana różnica, zmieniamy po jednym ustawieniu względem konfiguracji odniesienia.

Sprawdzamy też dokładność samego liczenia. Przy kwadraturze Gaussa zwiększamy liczbę punktów na ścieżce i patrzymy, czy suma wkładów odtwarza zmianę wyniku klasy, czy indywidualne oceny słów się stabilizują i czy lista najwyżej ocenionych słów przestaje się zmieniać. Siedem ustawień na 96 wejściach testowych daje 672 kombinacje. Kryteria przeszło 527 z nich.

### 14. Historyczna diagnostyka: 50 i 128 kroków

Na wykresie porównujemy wcześniejsze obliczenia IG dla 50 i 128 kroków na danych walidacyjnych. Patrzymy na błąd zupełności. Jeśli model zmienił logit o 2,0 między punktem odniesienia a rzeczywistym wejściem, suma wkładów powinna dać około 2,0. Wykres pokazuje, jak daleko wynik obliczeń był od tej własności. Po zwiększeniu liczby kroków średni błąd zmalał we wszystkich czterech zbiorach.

To jeszcze nie mówi, czy oceny poszczególnych słów są stabilne. Dwa wkłady mogą zmienić się w przeciwnych kierunkach, a ich suma pozostanie taka sama. Na SNLI przy usuwaniu 20% pozycji średnie comp. i suff. też się wtedy nie zmieniły. Dlatego w późniejszej kontroli śledzimy jednocześnie sumę, oceny poszczególnych słów oraz zestaw najwyżej ocenionych słów.

### 15. Czy wybór punktu odniesienia zmienia wynik po usunięciu słów?

Tu zmieniamy punkt, z którego startuje IG. W jednym wariancie zaczynamy od wektora złożonego z samych zer, a w drugim od embeddingu tokenu PAD, czyli znacznika używanego do dopełniania krótszych sekwencji. Dla każdego wariantu bierzemy wskazane przez niego 20% najwyżej ocenionych słów, usuwamy je i mierzymy spadek prawdopodobieństwa pierwotnej klasy. To jest comprehensiveness, w skrócie comp. Wyższe comp. oznacza, że usunięte słowa mocniej wpływały na wynik w tym teście.

Dla każdego wejścia odejmujemy spadek uzyskany z rankingiem PAD od spadku uzyskanego z rankingiem z wektora zerowego. Na SST-2 średnia różnica to około +15 p.p., więc większy spadek dało usunięcie słów wybranych przez IG startujące od wektora zerowego. Na SNLI różnica to około -24 p.p., więc większy spadek dało usunięcie słów wskazanych przez wariant PAD. Zestawiamy wyłącznie wejścia, dla których oba obliczenia przeszły kontrolę zbieżności. Na PolEmo2 zostało ich tylko 10. Wszystkie pokazane przedziały obejmują zero, więc wyniki nie wskazują punktu startowego, który konsekwentnie daje wyższe comp.

### 16. Czy sposób liczenia IG zmienia ocenę ważnych słów?

Pierwsza decyzja dotyczy tego, który wynik modelu wyjaśniamy. Logit jest surowym wynikiem jednej klasy. Prawdopodobieństwo zmienia się także wtedy, gdy zmieniają się wyniki klas konkurencyjnych. Dlatego słowo może mieć inną ocenę zależnie od tego, na którą z tych wielkości patrzymy. Na SNLI po zmianie logitu na prawdopodobieństwo zestaw najważniejszych 20% słów zmienił się w 17 z 22 wejść, które przeszły obie kontrole. Na PolEmo2 zmienił się w 13 z 13, przy małej próbie.

Druga decyzja dotyczy słów rozbitych przez tokenizer. Jeśli dwie części słowa mają wkłady 0,3 i 0,5, suma daje 0,8, a średnia 0,4. Słowo złożone z jednej części ma ten sam wynik w obu wariantach, więc zmienia się względna pozycja słów o różnej liczbie części. Z każdej listy usuwamy wskazane przez nią najważniejsze 20% słów. Gdy do tworzenia listy użyliśmy średniej zamiast sumy, usunięcie słów powodowało mniejszy spadek prawdopodobieństwa, o około 4 p.p. na SST-2 i 9 p.p. na PolEmo2. Na SNLI różnica między tymi spadkami była bliska zeru.

### 17. Jak wkłady wymiarów embeddingu zmieniają ranking słów?

W poprzednim slajdzie łączyliśmy kilka części jednego słowa. Teraz patrzymy do środka pojedynczego tokenu. Token model widzi jako wektor liczb, a IG oblicza osobny wkład dla każdego wymiaru tego wektora. Żeby ułożyć ranking, potrzebujemy jednej liczby. Możemy zsumować wkłady albo wybrać ten o największej wartości bezwzględnej i zachować jego znak.

Jeśli wkłady wynoszą +0,7, -0,6 i +0,1, to suma daje +0,2, bo wkłady częściowo się znoszą. Najsilniejszy wymiar daje +0,7. Tak duża różnica w ocenie może przesunąć token wysoko w rankingu. W danych zmienił się skład najważniejszych 20% słów w 68 z 70 wejść, dla których oba ustawienia przeszły kontrolę. Średnie comp. było niższe przy wyborze najsilniejszego wymiaru we wszystkich ośmiu zestawieniach zbioru i perturbacji, choć tylko w trzech przedziały leżały w całości poniżej zera. W tym eksperymencie wybór redukcji silnie wpływał na to, które słowa trafiały do wyjaśnienia.

### 18. Czy rollout jest bliżej rankingu IG niż surowa uwaga?

Chcemy sprawdzić, czy uwzględnienie przepływu uwagi przez kolejne warstwy daje ranking słów bliższy IG niż użycie samej uwagi z ostatniej warstwy. Dla każdego tekstu tworzymy trzy rankingi. IG służy jako wspólny punkt odniesienia. Spearman ocenia, czy słowa zajmują podobne miejsca w dwóch rankingach, więc w tym teście wyższa korelacja oznacza większe podobieństwo do IG.

W pierwszej wersji IG zachowuje znak. Słowa wspierające klasę i słowa działające przeciw niej zajmują różne miejsca w rankingu. Wtedy rollout jest bliżej IG tylko dla jednego z sześciu zestawień zbioru i treningu. W drugiej wersji bierzemy wartości bezwzględne IG, więc liczy się siła wkładu w dowolną stronę. Na SNLI rollout ma wtedy przewagę we wszystkich trzech treningach. Przewaga rollout zależy więc od tego, jak definiujemy ważność słowa. Samo podobieństwo rankingów mówi o zgodności z IG. Reakcję predykcji na zmianę słów sprawdzamy przez testy wierności.

### 19. Czy nietypowość tekstu wyjaśnia reakcję modelu?

Wiemy już, że metoda może inaczej wypaść po usunięciu słów i po zastąpieniu ich maską. Sprawdzamy jedno możliwe wyjaśnienie. Czy model mocniej reaguje dlatego, że zmodyfikowany tekst jest mniej podobny do tego, co widział w treningu?

Nietypowość oceniamy za pomocą prostego modelu bigramowego uczonego na oryginalnych tekstach treningowych. Model patrzy, jak przewidywalne jest następne słowo na podstawie poprzedniego. Rzadkie połączenia, także te ze znacznikiem maski, zwiększają wynik nietypowości. Maskowanie podnosiło go bardziej niż usuwanie w każdym z czterech zbiorów.

Potem dla tej samej wypowiedzi patrzymy na siedem metod XAI. Dla każdej liczymy dwie różnice między maskowaniem a usuwaniem. Pierwsza mówi, o ile bardziej nietypowy stał się tekst. Druga mówi, o ile silniejsza była reakcja modelu, czyli bezwzględna zmiana prawdopodobieństwa pierwotnej klasy. Korelacja Spearmana sprawdza, czy metody z dużą pierwszą różnicą mają zwykle dużą drugą różnicę. Potem uśredniamy korelacje po tekstach.

Gdyby większa nietypowość szła w parze z silniejszą reakcją, oczekiwalibyśmy dodatnich korelacji. Wyniki są bliskie zeru lub ujemne. Na przykład w CDSC-E dla suff. średnia korelacja wynosi -0,14. Maskowanie daje więc mniej typowy tekst według modelu bigramowego, ale test nie pokazuje, żeby większa nietypowość konsekwentnie szła w parze z silniejszą reakcją predykcji.

### 20. BiLSTM A i B: ile par testowych weszło do porównania IG?

Na poprzednim spotkaniu pokazaliśmy, jak sprawdzamy sumę i stabilność wkładów IG dla BiLSTM B na sześciu parach walidacyjnych z każdego zbioru. Teraz przechodzimy do porównania dwóch architektur na teście. A koduje przesłankę i hipotezę jako jeden ciąg, a B koduje każde zdanie osobno i dopiero potem łączy ich reprezentacje. Oba modele dostają te same 250 par testowych z każdego zbioru.

Najważniejsza jest ostatnia kolumna tabeli. Pokazuje, dla ilu par obliczenia IG przeszły kontrolę u obu modeli. Na SNLI zostało wszystkich 250 par. Na CDSC-E wariant B przeszedł kontrolę na wszystkich 250, a wariant A na 246. Te cztery pary pomijamy w porównaniu obu modeli. Dzięki temu na następnym slajdzie zestawiamy wyniki A i B na tych samych wejściach.

### 21. BiLSTM B ma wyższe comp. przy obu perturbacjach

Każda liczba w tabeli to wynik B minus wynik A na tych samych parach. W comp. usuwamy albo maskujemy najważniejsze 20% słów i patrzymy, jak mocno spada wynik pierwotnej klasy. Większy spadek jest pożądany, bo wskazane słowa okazały się ważne w tym teście. W suff. zachowujemy najważniejsze 20%, a resztę usuwamy albo maskujemy. Chcemy wtedy małego spadku, bo zachowane słowa powinny wystarczyć do podtrzymania wyniku.

Spójrzmy na CDSC-E przy maskowaniu. Comp. jest dla B wyższe o 26,5 p.p., a suff. niższe o 34,3 p.p. Oba wyniki idą w pożądanym kierunku. Przy usuwaniu comp. też jest wyższe dla B, ale suff. rośnie, czyli same zachowane słowa słabiej podtrzymują wynik B. Ten wzorzec widać w obu zbiorach oraz na podzbiorze par, którym A i B przypisały tę samą klasę. B wypada lepiej w comp., a ocena według suff. zależy od sposobu zmiany tekstu.

### 22. LIME i SHAP pokazują podobny wzorzec A/B

Sprawdzamy teraz, czy podobną zależność między A i B widać przy innych wyjaśnieniach niż IG. Pokazujemy dwa konkretne ustawienia z poprzedniego slajdu. Pierwsza kolumna to comp. przy usuwaniu, czyli spadek po usunięciu słów wskazanych przez metodę. Druga to suff. przy maskowaniu, czyli spadek, kiedy zachowujemy wskazane słowa i maskujemy resztę.

Dla przykładu na SNLI SHAP daje dla B comp. wyższe o 7,4 p.p. i suff. niższe o 15,1 p.p. LIME pokazuje te same kierunki różnic. Powtarza się to na CDSC-E i dotyczy obu przedstawionych ustawień oceny. Tutaj mamy po 250 par na zbiór, bo LIME i SHAP korzystają z innego sposobu liczenia wyjaśnień niż całkowanie w IG. Pokazane liczby dotyczą seeda metody 101.

### 23. Koszt wyjaśnienia a wierność na SNLI

Przy wyborze metody liczy się również czas oczekiwania na wyjaśnienie. W tym zestawieniu okluzja zajmowała średnio 0,12 sekundy, LIME 0,91 sekundy, a SHAP 3,34 sekundy. Każdy z tych czasów dotyczy samego obliczenia wyjaśnienia. Mierzyliśmy je na 10 celowo dobranych wejściach walidacyjnych, na tej samej Tesli T4.

Comp. i suff. pochodzą z osobnego pomiaru na 250 parach testowych, przy usuwaniu i progu 20%. LIME daje największy spadek po usunięciu wskazanych słów, około 92 p.p. według comp. SHAP najlepiej podtrzymuje wynik po zachowaniu wskazanych słów, ze spadkiem około 8 p.p. według suff. Okluzja wygrywa czasem, LIME w comp., a SHAP w suff. W tym ustawieniu wybór zależy od tego, na której z tych właściwości nam zależy.

### 24. Od własnego tekstu do wyjaśnienia

Aplikacja pozwala najpierw sprawdzić własne wejście. W Eksploratorze wybieram model, wpisuję opinię albo parę zdań i dostaję predykcję oraz wyjaśnienie. W Porównaniu metod mogę zobaczyć, czy różne wyjaśnienia wyróżniają te same słowa. Mogę też zmienić strategię usuwania lub maskowania i zobaczyć, jak wynik modelu reaguje na modyfikację tekstu.

Przykładowo mogę wpisać opinię o hotelu, sprawdzić, jaki sentyment przewiduje model, a potem zobaczyć, czy różne metody przypisują największą ważność tym samym słowom. Do takich obliczeń na żywo potrzebujemy uruchomionego backendu i wag wybranego modelu.

### 25. Co można zrobić w aplikacji?

Aplikacja pozwala przejść od pojedynczego przykładu do wyników całego eksperymentu. W Eksploratorze i Porównaniu metod badamy własny tekst. W Wynikach modeli porównujemy accuracy, macro-F1 i wykresy dla wybranego zbioru. W zakładce Wierność możemy sprawdzić, jak metody wypadają w comp. i suff. przy usuwaniu i maskowaniu, oraz zobaczyć zapisane pomiary czasu.

Pozostałe widoki odpowiadają na pytania, które pojawiły się w prezentacji. Artefakty NLI pokazują reakcję na podmianę przesłanki. W Zgodności e-SNLI wybieramy parę i porównujemy podświetlenia człowieka z metodami. W Ablacjach można zobaczyć, jak ustawienia IG wpływają na wierność i błąd obliczeń. Aplikacja pokazuje tam zapisane wyniki walidacyjne, a końcowe kontrole zbieżności są w raporcie. Zakładka Postęp zbiera zakres projektu, a interaktywny przewodnik pokazuje, jak korzystać z poszczególnych widoków.

### 26. Odpowiedzi na pytania badawcze

Pokazaliśmy już wyniki eksperymentów i to, jak można je przeglądać w aplikacji. Wróćmy teraz do czterech pytań, od których zaczęliśmy. Przy każdym krótko powiem, co wyniki pozwalają stwierdzić i od jakich warunków zależy odpowiedź.

### 27. Czy ustawienia IG zmieniają wybór ważnych słów?

Czy IG wskaże inne ważne słowa, jeśli zmienimy punkt startowy albo sposób sprowadzenia wkładów tokenu do jednej liczby? W badanych przypadkach tak. Najmocniej widać to przy zmianie sumy na najsilniejszy wymiar. W 68 z 70 wspólnie zaakceptowanych wejść zmienił się zestaw najważniejszych 20% słów.

Dla punktu odniesienia odpowiedź jest mniej jednoznaczna. Zmiana z PAD na zero prowadziła do różnych wyników, a przedziały dla różnic comp. przy usuwaniu obejmowały zero w każdym zbiorze. Wyniki pokazują, że wybór ustawienia może zmieniać ranking słów. To, czy zmiana ustawienia daje wyższe comp., zależy od zbioru i od tego, co zmieniamy.

### 28. Kiedy rollout daje ranking bliższy IG?

Czy połączenie uwagi z wielu warstw daje ranking słów bliższy IG niż sama uwaga z ostatniej warstwy? Tylko w części przypadków. Kiedy bierzemy pod uwagę znak wkładu IG, rollout daje wyższą korelację w jednym z sześciu porównań. Gdy patrzymy na siłę wkładu bez względu na znak, na SNLI rollout jest bliższy IG we wszystkich trzech treningach.

Dlatego mówimy o częściowym wsparciu hipotezy. Przewaga rollout pojawia się na SNLI przy określonym sposobie układania rankingu. To wynik o zgodności z IG. O wierności informuje osobny test zmiany wejścia.

### 29. Jak usuwanie i maskowanie zmieniają ocenę metod?

Czy wybór między usuwaniem a maskowaniem zmienia ocenę metod? Tak. Kolejność metod potrafiła zmienić się po zmianie perturbacji. Drugie pytanie brzmi, czy da się to wyjaśnić tym, że jedna zmiana tworzy mniej typowy tekst.

Według modelu bigramowego maskowanie rzeczywiście zwiększało nietypowość silniej. Jednak w obrębie tego samego wejścia metody z większym wzrostem nietypowości nie miały regularnie większej zmiany predykcji. Zmiana perturbacji wpływała na ranking metod. Test z bigramami nie potwierdził, że za tę zmianę odpowiadała większa nietypowość tekstu.

### 30. Udział hipotezy a reakcja na podmianę przesłanki

Czy model słabiej reaguje na podmianę przesłanki, gdy wyjaśnienie przypisuje większą część ważności hipotezie? Po uwzględnieniu długości obu zdań i prawdziwej klasy taki wzorzec widzimy w części konfiguracji. Dla IG po kontroli zbieżności korelacja na SNLI jest bliska zeru, a na CDSC-E jest ujemna. Przedziały dla zmiany korelacji między wcześniejszym a przeliczonym IG obejmują zero w obu zbiorach.

Mamy też osobny wynik interwencji na słowach. Gdy zmienialiśmy tyle samo wysoko ocenionych słów w każdym zdaniu, zmiana w hipotezie obniżała prawdopodobieństwo mocniej niż zmiana w przesłance. Wniosek dotyczy tych konkretnych zmian i obu badanych modeli. Związek między udziałem hipotezy a reakcją na podmianę widać w części konfiguracji. Wielkość reakcji zależy od tego, jak zmieniamy wejście oraz jakie przypadki analizujemy.

### 31. Wnioski z nowych eksperymentów

Zbiorę cztery wyniki. Po pierwsze, w NLI reakcja na podmianę całej przesłanki zależy od klasy. Kiedy zmieniamy tyle samo wybranych słów, model reaguje mocniej na zmianę hipotezy. Ten drugi wynik pochodzi z eksperymentu z wcześniejszym IG liczonym w 50 krokach.

Po drugie, w e-SNLI LIME ma najwyższą średnią zgodność z ludźmi, około 30%, a oba warianty IG dają po 21,1% na wspólnych 197 parach. Po trzecie, sama konfiguracja IG może zmienić listę ważnych słów nawet po sprawdzeniu stabilności obliczeń. Najsilniejszy wymiar zmienił tę listę w 68 z 70 wspólnie zaakceptowanych wejść. Po czwarte, BiLSTM B miał wyższe comp. przy usuwaniu i maskowaniu, a ocena według suff. zmieniała się wraz ze sposobem perturbacji.

Dlatego przy wyniku XAI warto zawsze powiedzieć, jakie pytanie zadajemy. Zgodność z człowiekiem, reakcja modelu na zmianę wejścia i stabilność obliczeń IG to trzy różne własności wyjaśnienia.

### 32. Granice wniosków

Najważniejsze ograniczenie dotyczy przykładów, które weszły do porównań. Gdy wymagamy zbieżności IG w obu wariantach, zostaje mniej wejść, a ich rozkład długości i klas może się zmienić. Dla niektórych porównań PolEmo2 próbka jest mała. Ablacje dotyczą jednego treningu na zbiór, a każdy przedział opisuje pojedynczy kontrast. Przy wielu takich porównaniach pojedynczy wyraźny wynik trzeba czytać ostrożnie.

Ograniczenia zależą też od testu. Podmiana całej przesłanki może zmienić rzeczywistą relację między zdaniami, więc mierzymy wrażliwość pierwotnej predykcji. W e-SNLI wynik dotyczy poprawnie sklasyfikowanych par jednego modelu, które przeszły kontrolę IG. Podobieństwo attention rollout do IG zależy z kolei od tego, czy w rankingu zachowujemy znak wkładu.

W audycie SST-2 znaleźliśmy frazy treningowe i walidacyjne pochodzące z tych samych zdań źródłowych. To ogranicza niezależność walidacji. Audyt nie wykazał takiej wspólności lokalnego testu z oryginalnym treningiem w sprawdzonych danych.

### 33. Co zamykamy po spotkaniu 4?

Na koniec mamy porównanie modeli dla sentymentu i NLI w dwóch językach, od modeli bazowych przez BiLSTM po Transformery. Dla wyjaśnień zmierzyliśmy wierność i koszt, porównaliśmy zaznaczenia metod z ludźmi oraz sprawdziliśmy, kiedy wynikom IG można ufać numerycznie. Osobno zbadaliśmy, jak modele NLI reagują na zmianę przesłanki i hipotezy.

Aplikacja pozwala przejrzeć te eksperymenty i sprawdzić własny tekst. Po prezentacji zostało nam dokończyć raport i oddać projekt.

### 34. Pytania

Dziękujemy za uwagę. Chętnie wrócimy do wybranego przykładu lub wyniku. Szczegóły protokołów, liczebności i przedziały są w raporcie, a źródła liczb oraz komendy odtworzenia w README prezentacji.
