# Finalny plan na spotkanie 2

## 1. Na początek: dokument PDF

- Przypominamy temat i cel projektu: porównanie lokalnych metod XAI w zadaniach klasyfikacji sentymentu i wnioskowania z języka naturalnego.
- Wyjaśniamy, że dokumentacja będzie rozwijana przez cały projekt. Docelowo zbierze opis metod, eksperymentów, wyników i wniosków ze wszystkich etapów.

### Fragment 1. Motywacja

- Skupiamy się na metodach lokalnych, czyli wyjaśnianiu pojedynczych decyzji modelu.
- Analizujemy teksty angielskie i polskie, ale korzystamy z różnych zbiorów danych. Różnic wyników nie możemy więc przypisywać wyłącznie językowi.
- Badamy dwa zadania: klasyfikację sentymentu oraz NLI, czyli wnioskowanie z języka naturalnego. W NLI model otrzymuje przesłankę i hipotezę i rozpoznaje, czy hipoteza wynika z przesłanki, jest z nią sprzeczna, czy relacja pozostaje nierozstrzygnięta.
- Zbiory danych: SST-2 (EN) i PolEmo2.0-IN (PL) dla sentymentu oraz SNLI (EN) i CDSC-E (PL) dla NLI.
- Porównujemy trzy rodziny modeli:
    - TF-IDF + regresja logistyczna - prosty, interpretowalny punkt odniesienia.
    - BiLSTM - model neuronowy uwzględniający kolejność słów i kontekst z obu kierunków.
    - DistilBERT dla EN i HerBERT dla PL - planowane modele transformerowe.

### Fragment 2. Stan wiedzy

- Przejrzeliśmy literaturę dotyczącą metod wyjaśniania, sposobów ich oceny, sporu o interpretację attention oraz artefaktów w danych NLI.
- Z przeglądu wynika, że ocena wyjaśnienia zależy także od konfiguracji eksperymentu: modelu, punktu odniesienia, agregacji ważności i sposobu usuwania słów.
- W prezentacji omawiamy wybrane prace, które bezpośrednio uzasadniają nasze decyzje metodologiczne.

### Fragment 2.2. Metody atrybucji

- **LIME:** tworzy zmodyfikowane wersje konkretnego tekstu i sprawdza odpowiedzi modelu. Na tej podstawie dopasowuje prosty model lokalny, który przybliża wpływ poszczególnych cech na badaną predykcję.
- **SHAP:** przypisuje cechom wkłady oparte na ich marginalnym wpływie w różnych zestawach obecnych cech. Dla tekstu wynik zależy m.in. od sposobu zastępowania nieobecnych słów; w projekcie planujemy wariant Partition SHAP.
- **Integrated Gradients (IG):** porównuje wejście z wybranym punktem odniesienia i sumuje gradienty wzdłuż ścieżki między nimi. W NLP obliczenia wykonujemy na embeddingach, a otrzymane wkłady agregujemy do tokenów i słów.
- **Attention rollout:** łączy macierze attention z kolejnych warstw transformera, uwzględniając połączenia rezydualne. Przybliża przepływ informacji między tokenami, ale sam w sobie nie gwarantuje wiernego wyjaśnienia konkretnej klasy.

### Pozostałe fragmenty dokumentu PDF

- Krótko pokazujemy strukturę metodologii, dotychczasowe wyniki i plan eksperymentów. Szczegóły omawiamy na slajdach.

## 2. Prezentacja

### 1. Tytuł

- Przedstawiamy temat projektu i autorów. Zaznaczamy, że pokazujemy wyniki Etapu 2: przygotowanie fundamentu do porównania metod XAI.

### 2. Plan prezentacji

- Krótko przedstawiamy kolejność: cel, literatura i decyzje, dane EN/PL, modele i wyniki, aplikacja oraz kolejne etapy.

### 3. Cel projektu

- Naszym celem jest porównanie lokalnych metod XAI i ocena **wierności wyjaśnień**, czyli tego, czy wskazują one na informacje rzeczywiście wykorzystywane przez model.
- Przypominamy pytania badawcze: która metoda jest najbardziej wierna, czy implementacje są poprawne, czy wyjaśnienia ujawniają zależność od hipotezy w NLI i czy podobne obserwacje pojawiają się w polskich zadaniach.

### 4. Dzisiaj = Etap 2 (Fundament)

- Przedstawiamy, co już mamy:
    - Przegląd literatury i wynikające z niego decyzje metodologiczne.
    - Przygotowane dane angielskie i polskie.
    - Modele TF-IDF + regresja logistyczna, w tym wariant NLI korzystający tylko z hipotezy.
    - Modele BiLSTM z embeddingami uczonymi od zera; w NLI przesłankę i hipotezę łączymy w jedną sekwencję separatorem `<sep>`.
    - Analizę współczynników cech dla poszczególnych klas. To diagnostyka modelu liniowego; pełne lokalne XAI dla modeli neuronowych jest jeszcze przed nami.
- W następnych etapach planujemy:
    - DistilBERT dla EN i HerBERT dla PL.
    - Porównanie embeddingów: GloVe dla EN oraz fastText dla EN/PL.
    - Wariant NLI z osobnym kodowaniem przesłanki i hipotezy, czyli bi-encoder.
    - Pełne metody XAI, ocenę wierności i eksperymenty porównawcze.

### 5. XAI: lokalne vs globalne - definicje

- Metody globalne opisują ogólne prawidłowości działania modelu, np. cechy zwykle kojarzone z daną klasą.
- Metody lokalne odpowiadają na pytanie: dlaczego model przypisał **ten konkretny przykład** do danej klasy?
- Przykład: ogólna dodatnia waga słowa „wonderful” w regresji logistycznej to informacja o modelu. Wkład tego słowa w konkretną opinię zależy również od jego wartości TF-IDF w tej opinii.

### 6. Dlaczego wybraliśmy metody lokalne?

- Materiał dołączony do tematu, czyli przegląd Saleema i współautorów, dotyczy głównie interpretacji globalnej. Zapoznaliśmy się z nim, ale nasz cel to analiza pojedynczych decyzji.
- **Madsen i in. (2022), „Post-hoc Interpretability for Neural NLP: A Survey”:** porządkują metody wyjaśniania modeli NLP i sposoby ich weryfikacji. Dla nas najważniejsze jest to, że różne metody i różne kryteria oceny mogą odpowiadać na inne pytania, więc potrzebujemy wspólnego protokołu porównań. [Praca](https://doi.org/10.1145/3546577).
- **Atanasova i in. (2020), „A Diagnostic Study of Explainability Techniques for Text Classification”:** porównują metody na różnych zadaniach i architekturach za pomocą zestawu właściwości diagnostycznych, m.in. wierności, zgodności z adnotacjami człowieka i kosztu. Wynik zależy od modelu, zadania i sposobu obliczania ważności; sama atrakcyjna wizualizacja nie wystarcza do oceny metody. [Praca](https://aclanthology.org/2020.emnlp-main.263/).
- Wybieramy IG, LIME, SHAP i attention rollout, bo możemy dla nich porównać rankingi słów i sprawdzić, jak zmiana tych słów wpływa na konkretną predykcję.

### 7. Jak oceniać wyjaśnienia - ERASER

- **DeYoung i in. (2020), ERASER:** benchmark łączący zbiory NLP z fragmentami uzasadnień zaznaczonymi przez ludzi oraz metrykami oceny wyjaśnień. Rozróżnia zgodność z ludzkimi uzasadnieniami od wierności zachowaniu modelu. To nie jest to samo: wyjaśnienie może brzmieć sensownie, a nie odzwierciedlać sposobu działania modelu. [Praca](https://aclanthology.org/2020.acl-main.408/).
- Nasze główne pytanie: czy słowa uznane za ważne rzeczywiście wpływają na wynik modelu?
- **Comprehensiveness:** usuwamy najważniejsze słowa i mierzymy spadek prawdopodobieństwa pierwotnie wyjaśnianej klasy. Większy spadek sugeruje, że usunęliśmy informacje istotne dla tej decyzji.
- **Sufficiency:** zostawiamy tylko najważniejsze słowa i ponownie mierzymy spadek prawdopodobieństwa tej samej klasy. Mniejszy spadek sugeruje, że wybrany fragment wystarcza do podtrzymania decyzji.
- Przykład: jeżeli „świetny” jest kluczowe w opinii „To świetny film”, to po jego usunięciu pewność klasy pozytywnej powinna spaść, a po pozostawieniu samego „świetny” powinna pozostać stosunkowo wysoka.
- Porównujemy metody przy takim samym odsetku wybranych słów. Metryki dotyczą zmiany prawdopodobieństwa, więc wynik może się zmienić także wtedy, gdy przewidywana klasa pozostaje ta sama.

### 8. ERASER - pułapki (dlaczego dwie strategie)

- **Problem 1 - wejścia spoza rozkładu:** po usunięciu słów tekst może stać się niegramatyczny lub nietypowy. Spadek pewności może częściowo wynikać z takiego zaburzenia, a nie wyłącznie z usunięcia najważniejszej informacji.
- **Problem 2 - podobieństwo metody i ewaluacji:** LIME i SHAP szacują ważność na podstawie perturbowanych tekstów. Jeśli test wierności wykorzystuje bardzo podobne perturbacje, może premiować metody dostosowane do tej operacji. Ranking metod może więc zależeć od sposobu pomiaru.
- Przegląd Madsena pokazuje szerszy problem: wyniki trudno porównywać, gdy badania stosują różne definicje i procedury ewaluacji. Dlatego jawnie określamy naszą procedurę i sprawdzamy jej warianty.
- W Etapie 3 uwzględnimy dwie strategie: **delete**, czyli fizyczne usuwanie słów, oraz **mask**, czyli zastępowanie ich przyjętym tokenem zastępczym. Obie zmieniają wejście; porównanie ogranicza zależność wniosków od pojedynczej strategii, ale nie usuwa całkowicie problemu.
- Dodajemy proste punkty odniesienia:
    - **Random:** losowy ranking słów. Sprawdzamy, czy badana metoda wybiera informacje skuteczniej niż przypadek.
    - **Occlusion:** usuwamy lub zastępujemy pojedyncze słowo i mierzymy zmianę wyniku. To bezpośredni test wpływu pojedynczej perturbacji, choć nie opisuje wszystkich interakcji między słowami.
    - **Gradient × input:** mnożymy gradient wyniku klasy przez wartości embeddingu i agregujemy wymiary. To tani punkt odniesienia wykorzystujący lokalną wrażliwość modelu, bez całkowania po ścieżce jak w IG.

### 9. Artefakty hipotezy w NLI

- **Gururangan i in. (2018), „Annotation Artifacts in Natural Language Inference Data”:** pokazują, że sposób tworzenia hipotez pozostawia wskazówki związane z etykietą, np. negacje częściej występują przy sprzeczności. Model widzący tylko hipotezę osiąga około 67% accuracy na SNLI, mimo braku przesłanki. [Praca](https://aclanthology.org/N18-2017/).
- **Poliak i in. (2018), „Hypothesis Only Baselines in Natural Language Inference”:** sprawdzają modele tylko hipotezy na dziesięciu zbiorach NLI. Na wielu z nich taki model przewyższa baseline większościowy, co uzasadnia stosowanie go jako kontroli diagnostycznej. [Praca](https://aclanthology.org/S18-2023/).
- Problem polega na tym, że model może wykorzystywać regularności hipotezy zamiast rozpoznawać relację między dwoma zdaniami. Hipoteza nie wystarcza do poprawnego rozwiązania NLI w ogólności, ale może wystarczać do wielu trafień w konkretnym zbiorze.
- Już teraz mamy baseline tylko hipotezy dla SNLI i CDSC-E. Porównujemy go z modelem pary oraz z modelem większościowym, szczególnie ważnym przy niezrównoważonych klasach CDSC-E.
- **M_H:** udział całkowitej masy ważności przypisany słowom hipotezy, z pominięciem tokenów specjalnych. Intuicyjnie: jaka część wyjaśnienia przypada na H, a jaka na P? Sprawdzamy też średnią ważność na słowo, bo dłuższy segment może naturalnie zebrać większą masę.
- **Test interwencyjny:** zachowujemy hipotezę i podmieniamy przesłankę. Mierzymy zmianę prawdopodobieństwa i klasy. Sprawdzimy, czy wysokiemu M_H towarzyszy mała wrażliwość na zmianę P.
- Wysokie M_H samo nie dowodzi ignorowania przesłanki. Losowa podmiana P nie nadaje też nowej parze znanej etykiety, więc brak zmiany predykcji nie jest automatycznie błędem semantycznym.

### 10. Attention is not Explanation (Jain & Wallace, 2019)

- Autorzy sprawdzają, czy wagi attention w modelach z enkoderami rekurencyjnymi odpowiadają znaczeniu wejścia dla predykcji. Badania obejmują m.in. klasyfikację tekstu i NLI. [Praca](https://aclanthology.org/N19-1357/).
- Attention często słabo koreluje z ważnością mierzoną gradientami i usuwaniem pojedynczych elementów wejścia. Autorzy znajdują też bardzo różne rozkłady attention, które dają niemal tę samą predykcję.
- Intuicja: jeśli można mocno zmienić to, na co model rzekomo „patrzy”, bez istotnej zmiany wyniku, same wagi attention nie wystarczają jako dowód wpływu słów na decyzję.
- Dla nas to argument, żeby attention poddać ocenie wierności. Badanie nie rozstrzyga bezpośrednio jakości attention rollout w transformerach.

### 11. Attention is not not Explanation (Wiegreffe & Pinter, 2019)

- To odpowiedź na poprzednią pracę. Autorzy podkreślają, że ocena zależy od definicji wyjaśnienia i całego modelu; istnienie innego rozkładu wag dającego podobny wynik nie przekreśla automatycznie użyteczności oryginalnego attention. [Praca](https://aclanthology.org/D19-1002/).
- Proponują cztery kontrole: attention jednostajne, porównanie modeli z różnymi ziarnami losowymi, test diagnostyczny z zamrożonymi wagami oraz trening całego modelu z attention celowo różniącym się od bazowego.
- Intuicja: sprawdzamy, czy wyuczone attention wnosi użyteczną informację i czy jego zmienność jest większa niż zwykła zmienność między treningami.
- U nas attention rollout będzie tanim punktem odniesienia dla transformerów. Podejrzewamy słabszą wierność, ponieważ rollout śledzi przepływ attention, ale bezpośrednio nie mierzy wpływu tokenów na wynik wybranej klasy i nie odtwarza wszystkich operacji modelu.
- To **hipoteza do sprawdzenia**, a nie ustalony ranking względem IG, LIME i SHAP. Obie omawiane prace dotyczą przede wszystkim attention w modelach rekurencyjnych; nie przenosimy ich wyników wprost na rollout.

### 12. Literatura → decyzje - dlaczego tak?

- **Lokalne XAI + ERASER:** chcemy wyjaśniać konkretne decyzje i mierzyć ich wierność przez comprehensiveness oraz sufficiency, zamiast oceniać wyłącznie wygląd map ważności.
- **Gururangan / Poliak:** wprowadzamy obowiązkowy baseline tylko hipotezy. Następnie zestawimy go z M_H i testem podmiany przesłanki.
- **Model liniowy TF-IDF + LR:** znamy dokładny wkład cech do logitu, czyli wyniku przed przekształceniem na prawdopodobieństwo. Dzięki temu możemy sprawdzić poprawność metod XAI na prostym, kontrolowanym przypadku.
- **Jain / Wiegreffe:** attention traktujemy jako metodę wymagającą empirycznej oceny, a nie wzorzec poprawnego wyjaśnienia.
- **e-SNLI:** wykorzystamy ludzkie zaznaczenia słów jako dodatkowy test zgodności wyjaśnień z uzasadnieniami człowieka. Taka zgodność nie zastępuje oceny wierności modelowi i dotyczy wyłącznie EN.

### 13. Decyzje metodologiczne - co i dlaczego

- **Perturbujemy przesłankę i hipotezę:** potrzebujemy ważności dla obu segmentów, żeby obliczyć M_H i zbadać rolę P. Perturbowanie wyłącznie hipotezy z góry pomijałoby rolę przesłanki; zachowujemy je jako osobny wariant porównawczy.
- **IG z punktem odniesienia opartym na [PAD]:** porównujemy embeddingi słów treści z reprezentacją wybranego tokenu odniesienia, zachowując tokeny specjalne. To nasza jawna decyzja eksperymentalna, a nie jedyny poprawny baseline; jego warianty sprawdzimy w ablacji.
- **Delete i mask:** chcemy sprawdzić, czy ranking metod utrzymuje się przy różnych sposobach zaburzania tekstu.
- **BiLSTM jako model pośredni:** jest nieliniowy i sekwencyjny, ale tańszy w treningu od transformera. Pozwala sprawdzić XAI na modelu bardziej złożonym niż regresja logistyczna.
- **Dlaczego ewentualnie CNN:** IG wymaga gradientów, a zoptymalizowane wykonanie LSTM przez cuDNN może wymagać dostosowania trybu obliczeń do ich wyznaczania. Jeżeli przeszkody techniczne uniemożliwią rzetelne użycie IG na BiLSTM, rozważymy CNN jako model pośredni. To wariant awaryjny, nie planowana zmiana wynikająca z obecnych metryk.
- **NLI teraz jako jedna sekwencja:** P i H rozdzielamy separatorem `<sep>`, co upraszcza wspólne wyjaśnienie całego wejścia. Później porównamy to z osobnym kodowaniem obu zdań; bi-encoder oznacza dwa przebiegi kodowania, nie tylko dwie tablice embeddingów.

### 14. Zadania i zbiory EN/PL

- SST-2: angielskie teksty o sentymencie pozytywnym lub negatywnym.
- PolEmo2.0-IN: polskie opinie z czterema klasami - positive, negative, neutral i ambiguous. Zachowujemy oryginalne cztery klasy.
- SNLI i CDSC-E: pary przesłanka–hipoteza z klasami entailment, neutral i contradiction.
- e-SNLI dostarcza dodatkowych ludzkich zaznaczeń słów dla EN; dla wybranych polskich danych nie mamy analogicznych adnotacji.

### 15. Protokół porównań EN/PL

- Stosujemy te same rodziny modeli i odpowiednie dla nich metody XAI w obu językach. Konkretne modele transformerowe są różne: DistilBERT i HerBERT.
- Wyniki i wierność oceniamy osobno dla każdego zbioru. Sprawdzamy, czy powtarzają się trendy i rankingi metod.
- Różnią się język, domena, liczba klas i rozmiar danych, więc bezpośrednia różnica accuracy między EN a PL nie mierzy wpływu samego języka.

### 16. SST-2 - przykłady

- Pokazujemy przykład pozytywny i negatywny oraz wyjaśniamy, że model otrzymuje jeden tekst.
- Oficjalny test GLUE nie ma publicznych etykiet. W naszym protokole jako test wykorzystujemy GLUE validation: 872 przykłady.

### 17. PolEmo2.0-IN - przykłady

- Pokazujemy przykłady wszystkich czterech klas i krótko omawiamy klasę ambiguous, np. opinię zawierającą ocenę mieszaną lub niejednoznaczną.
- Etykieta dotyczy całej opinii, nawet jeśli na slajdzie pokazujemy tylko jej fragment.

### 18. SNLI - przykłady (ta sama premisa)

- Pokazujemy, jak do jednej przesłanki przypisano trzy hipotezy o różnych relacjach. Etykiety wynikają z relacji całej pary, a nie z samego brzmienia hipotezy.
- Wspominamy, że e-SNLI dodaje uzasadnienia i zaznaczenia słów, które później wykorzystamy jako dodatkową ocenę wyjaśnień.

### 19. CDSC-E - przykłady

- Pokazujemy polskie przykłady trzech relacji NLI.
- Zaznaczamy przyjęty kierunek: zdanie B jest przesłanką, a zdanie A hipotezą. To ważne, ponieważ wynikanie jest relacją kierunkową.

### 20. Podziały i rozkłady klas - EN

- Pokazujemy rozmiary train, val i test dla SST-2 oraz SNLI. Dla SNLI korzystamy z podzbioru treningowego liczącego 50 000 par.
- Rozkłady klas są względnie zrównoważone, a proporcje w podziałach podobne. Dlatego accuracy i macro-F1 mają tu zbliżone wartości.

### 21. Podziały i rozkłady klas - PL

- Pokazujemy rozmiary podziałów dla PolEmo2.0-IN i CDSC-E. Zachowujemy oficjalne podziały danych.
- Klasy są niezrównoważone, choć proporcje są zbliżone między podziałami. W CDSC-E klasa neutral stanowi 74,4% testu, więc wysoka accuracy nie musi oznaczać dobrego rozpoznawania pozostałych klas.

### 22. Podział danych: co sprawdziliśmy?

- Sprawdziliśmy, czy identyczne teksty lub identyczne pary wejściowe powtarzają się między train, val i test. Dla wszystkich czterech zbiorów nie ma takich wspólnych wejść.
- Dla SST-2 najpierw grupujemy identyczne teksty, a dopiero potem dzielimy grupy z uwzględnieniem klas. Identyczne teksty nie trafiają więc jednocześnie do treningu i walidacji; zachowujemy ich oryginalne etykiety.
- To ważne, bo obecność tego samego wejścia w treningu i teście mogłaby zawyżać ocenę uogólniania: model widziałby oceniany tekst już podczas uczenia.
- Ta kontrola nie dowodzi pełnej niezależności danych. SST zawiera powiązane zdania i frazy, a w NLI różne pary mogą współdzielić pojedyncze zdania. Raportujemy dokładnie zakres sprawdzonej rozłączności.
- Dodatkowo zachowujemy oficjalne podziały PL i kontrolujemy kierunek B → A w CDSC-E.

### 23. TF-IDF + LR - przypomnienie

- TF-IDF zamienia tekst na wektor unigramów i bigramów. Cechy częste w danym tekście, ale rzadsze w korpusie, mogą uzyskać większą wagę.
- Regresja logistyczna sumuje wkłady cech i wyraz wolny, a następnie przelicza wynik na prawdopodobieństwa klas.
- Dla ustalonego wektora cech dokładny wkład cechy j do logitu klasy c to **w_c,j × x_j**. Sam współczynnik w opisuje model, a iloczyn w × x uwzględnia konkretny przykład.
- **Dlaczego inne metody powinny to odtwarzać:** w kontrolowanym modelu liniowym znamy odpowiedź algebraicznie. Przy wyjaśnianiu logitu i zerowym punkcie odniesienia IG daje dokładnie w × x, podobnie SHAP przy odpowiednim tle; LIME powinno odtworzyć lokalną zależność liniową, a wkłady uzyskujemy po uwzględnieniu x.
- To wymaga zgodnych warunków testu: tych samych cech i punktu odniesienia oraz braku renormalizacji po perturbacji. Usunięcie słowa przy normalizacji TF-IDF może zmieniać także inne cechy, a wyjaśnianie prawdopodobieństwa wprowadza nieliniowość. Nie oczekujemy więc automatycznie identycznych rankingów we wszystkich ustawieniach tekstowych.

### 24. Wyniki TF-IDF + LR - EN

- Pokazujemy wyniki testowe: SST-2 - 82,22% accuracy; SNLI - 62,02% dla pary i 62,66% dla samej hipotezy.
- **F1 dla jednej klasy:** łączy precision, czyli poprawność wskazań tej klasy, i recall, czyli odsetek wykrytych przykładów tej klasy. Jest ich średnią harmoniczną.
- **Macro-F1:** liczymy F1 osobno dla każdej klasy i uśredniamy wyniki. Każda klasa ma taką samą wagę, niezależnie od liczebności.
- **Micro-F1:** najpierw sumujemy trafienia i błędy wszystkich klas, a potem liczymy F1. Liczniejsze klasy mają większy wpływ; w naszym zadaniu jednej etykiety na przykład, przy uwzględnieniu wszystkich klas, micro-F1 jest równe accuracy.
- Dlatego przy niezrównoważonych danych pokazujemy macro-F1 obok accuracy. Model wybierający zawsze klasę większościową może mieć wysoką accuracy i słabe macro-F1.

### 25. Wyniki TF-IDF + LR - PL

- PolEmo2.0-IN: 82,69% accuracy i 78,61% macro-F1.
- CDSC-E: para osiąga 76,00% accuracy i 51,86% macro-F1, a sama hipoteza 75,20% i 44,08%.
- Dla porównania model większościowy na CDSC-E ma 74,40% accuracy, ale tylko 28,44% macro-F1. Pokazuje to, dlaczego sama accuracy byłaby niewystarczająca.

### 26. Metryki baseline - EN

- Na wykresach zestawiamy accuracy i macro-F1 dla SST-2 oraz SNLI. Zwracamy uwagę na podobieństwo wyniku pary i samej hipotezy.

### 27. Metryki baseline - PL

- Analogicznie pokazujemy wyniki dla PolEmo2.0-IN i CDSC-E. Przy CDSC-E podkreślamy różnicę między wysoką accuracy a znacznie niższym macro-F1.

### 28. SNLI: para vs hyp-only

- Model tylko hipotezy osiąga wynik zbliżony do modelu pary, a w tym przebiegu nawet nieco wyższy. To sygnał, że regularności samej hipotezy są silnie predykcyjne.
- Różnica między dwoma oddzielnie trenowanymi modelami nie dowodzi jeszcze, że model pary ignoruje przesłankę. Do tego potrzebujemy testu interwencyjnego.

### 29. CDSC-E: para vs tylko hipoteza

- Model pary ma wyższe macro-F1 niż model tylko hipotezy. Sama hipoteza pozostaje użytecznym punktem odniesienia, ale accuracy interpretujemy na tle silnej klasy większościowej.
- Nie zakładamy, że mechanizm artefaktów jest identyczny jak w SNLI. Sprawdzimy to osobno dla polskiego zbioru.

### 30. SST-2 - cechy per klasa

- Pokazujemy cechy o najsilniejszych współczynnikach dla poszczególnych klas i wskazujemy słowa zgodne z intuicją sentymentu.
- Wyjaśniamy znak: dodatni współczynnik wspiera daną klasę, ujemny działa przeciw niej. To opis współczynników modelu, nie pełne wyjaśnienie konkretnej opinii.

### 31. PolEmo2.0-IN - cechy czterech klas

- Analogicznie omawiamy cechy wszystkich czterech klas. Zwracamy uwagę, czy są to słowa oceniające, czy np. charakterystyczne słownictwo domeny.

### 32. SNLI hyp-only - artefakty leksykalne

- Pokazujemy, jakie słowa hipotezy mają silne współczynniki dla poszczególnych relacji. Łączymy tę obserwację z omówionymi artefaktami adnotacji.
- Takie słowa są statystycznymi wskazówkami w zbiorze, a nie regułami logicznymi poprawnymi dla każdej pary zdań.

### 33. CDSC-E: cechy modelu tylko hipotezy

- Analogicznie pokazujemy cechy modelu hipotezy dla CDSC-E. Sprawdzamy, jakie regularności mogą wspierać predykcję bez dostępu do przesłanki.

### 34. SNLI para: skąd biorą się silne wagi?

- Wśród 50 cech o największym module współczynnika udział hipotezy wynosi 98–100%, zależnie od klasy.
- To pokazuje dominację hipotezy **w tym zestawieniu wag cech**. Nie jest miarą attention ani dowodem, że przesłanka ma mały wpływ na każdą konkretną decyzję. Weryfikacja wymaga atrybucji na przykładach i podmiany przesłanki.

### 35. CDSC-E: premisa i hipoteza w wagach

- Pokazujemy udział cech przesłanki i hipotezy. Hipoteza ma duży udział, ale dominacja jest mniej skrajna niż w SNLI.
- Interpretujemy to jako diagnostykę współczynników, z takim samym zastrzeżeniem jak na poprzednim slajdzie.

### 36. Architektura BiLSTM

- Przedstawiamy potok: embedding → BiLSTM → uśrednianie stanów z pominięciem paddingu → liniowa warstwa klasyfikacyjna.
- Embedding zamienia token na wektor, a BiLSTM przetwarza sekwencję z obu kierunków. Uśrednianie tworzy jedną reprezentację tekstu, z której model przewiduje klasę.
- Dla NLI wejściem jest obecnie jedna sekwencja: przesłanka `<sep>` hipoteza. Nasz BiLSTM nie ma modułu attention; attention rollout planujemy dla transformerów.

### 37. Jak uczymy i oceniamy BiLSTM?

- Embeddingi uczymy od zera razem z resztą modelu. Trening wykorzystuje propagację wsteczną i optymalizator Adam.
- Dla EN wykonaliśmy ograniczone strojenie hiperparametrów. Ustawienia i checkpoint wybieramy na podstawie walidacji.
- Train służy do uczenia, val do doboru konfiguracji i wyboru modelu, a test do końcowej oceny. Nie dobieramy modelu na podstawie testu.
- Duża przewaga wyniku treningowego nad walidacyjnym wskazuje na ryzyko przeuczenia.

### 38. Co oznacza obcięcie tekstu?

- Model ma limit długości wejścia. Jeżeli tekst go przekracza, część tokenów nie trafia do modelu, ale cały przykład pozostaje w ocenie testowej.
- Predykcja i wyjaśnienie dotyczą fragmentu faktycznie widzianego przez model. Nie możemy przypisywać modelowi wykorzystania informacji z obciętej części.
- Dla polskich testów obcięcie dotyczy 50 z 722 opinii PolEmo2.0-IN, czyli 6,93%; w CDSC-E nie dotyczy żadnej z 1000 par.
- Dla NLI znaczenie ma również sposób rozdzielenia limitu między przesłankę i hipotezę. Informację o obcięciu odnosimy zawsze do konkretnego modelu, tokenizatora i limitu wejścia.

### 39. Wyniki BiLSTM - EN

- Pokazujemy wyniki walidacyjne i testowe dla SST-2 oraz SNLI. F1 w tabeli oznacza macro-F1, a wartości podano w procentach.
- Na teście SST-2 model osiąga 80,62% accuracy i 80,59% macro-F1; na SNLI odpowiednio 62,57% i 62,33%.

### 40. Wyniki BiLSTM - PL

- PolEmo2.0-IN: 77,42% accuracy i 75,80% macro-F1 na teście.
- CDSC-E: 75,70% accuracy i 60,39% macro-F1. Oceniamy oba wskaźniki, bo klasy są niezrównoważone.

### 41. TF-IDF vs BiLSTM - EN

- Na SST-2 TF-IDF + LR ma lepszy wynik testowy niż BiLSTM uczony od zera.
- Na SNLI najwyższe accuracy spośród pokazanych wariantów ma TF-IDF tylko hipotezy. Różnice są niewielkie i wymagają sprawdzenia na kolejnych niezależnych treningach.
- Bardziej złożona architektura nie gwarantuje lepszego wyniku przy danej ilości danych i danym sposobie uczenia.

### 42. TF-IDF vs BiLSTM - PL

- Na PolEmo2.0-IN TF-IDF + LR przewyższa BiLSTM w accuracy i macro-F1.
- Na CDSC-E BiLSTM poprawia macro-F1 z 51,86% do 60,39%, ale ma nieco niższą accuracy: 75,70% zamiast 76,00%. Nie mówimy więc ogólnie, że jest lepszy we wszystkich metrykach.

### 43. Różnice BiLSTM − TF-IDF - EN

- Wyjaśniamy, że wykres pokazuje różnicę wyników w punktach procentowych: wartości dodatnie oznaczają przewagę BiLSTM, a ujemne TF-IDF.
- Wskazujemy kierunek i skalę różnic dla SST-2 i SNLI, bez traktowania pojedynczego przebiegu jako ostatecznego rankingu modeli.

### 44. Różnice BiLSTM − TF-IDF - PL

- Analogicznie omawiamy różnice dla PolEmo2.0-IN i CDSC-E. Dla CDSC-E szczególnie widoczna jest poprawa macro-F1 o 8,53 p.p. przy spadku accuracy o 0,30 p.p.

### 45. SST-2: analiza pomyłek

- Pokazujemy macierze pomyłek i wskazujemy, jak często model myli sentyment pozytywny z negatywnym oraz odwrotnie.
- Wyjaśniamy osie macierzy zgodnie z podpisami na wykresie. Poza przekątną znajdują się błędne klasyfikacje.

### 46. PolEmo: analiza pomyłek

- Analogicznie omawiamy pomyłki między czterema klasami. Zwracamy uwagę na ambiguous, która jest najtrudniejsza dla BiLSTM: F1 wynosi około 0,473.

### 47. SNLI: analiza pomyłek

- Pokazujemy pomyłki między entailment, neutral i contradiction. Wskazujemy największe wartości poza przekątną i porównujemy wzorce błędów modeli.

### 48. CDSC-E: analiza pomyłek

- Zwracamy uwagę na pomyłki w stronę dominującej klasy neutral. Dla BiLSTM recall entailment wynosi tylko 17,89%, więc model rozpoznaje niewielką część prawdziwych przypadków wynikania.
- To konkretny przykład, dlaczego accuracy nie wystarcza do oceny tego zbioru.

### 49. Wnioski z dotychczasowych wyników

- TF-IDF + LR pozostaje silnym punktem odniesienia i przewyższa BiLSTM na obu zadaniach sentymentu.
- W NLI sama hipoteza daje użyteczny wynik, ale wnioski o roli przesłanki wymagają jeszcze testu interwencyjnego.
- Na CDSC-E BiLSTM poprawia macro-F1, choć nadal słabo rozpoznaje entailment. Na PolEmo trudna pozostaje klasa ambiguous.
- Obecne wyniki uzasadniają dalszą diagnostykę; różnice między modelami musimy jeszcze potwierdzić na kilku niezależnych treningach.

### 50. Aplikacja: stan na Etap 2

- Pokazujemy aplikację, w której można wybierać język i zbiór, przeglądać wyniki oraz analizy, a dla TF-IDF + LR także wyjaśnienia predykcji. Dostępne są również modele BiLSTM EN/PL.
- Kolejne modele i metody XAI będą dodawane wraz z postępem projektu. Rozróżniamy funkcje działające od zaplanowanych na mapie postępu.

### 51. Aplikacja: postęp EN/PL

- Uruchamiamy demo: wybór języka i zbioru, przykładowa predykcja, dostępne wyjaśnienie TF-IDF + LR, galeria analiz i mapa postępu.
- Pokazujemy, jak aplikacja łączy wyniki dla EN i PL oraz gdzie będą dostępne kolejne warianty modeli i metod.

### 52. Harmonogram projektu

- Etap 2: dane, TF-IDF + LR, BiLSTM, wyniki i działająca aplikacja.
- Etap 3: warianty embeddingów, bi-encoder NLI, DistilBERT i HerBERT, metody XAI oraz testy poprawności.
- Etap 4: pełne porównania wierności, diagnostyka artefaktów NLI i kilka niezależnych treningów.
- Etap 5: pełne ablacje, dodatkowe porównanie z e-SNLI, raport i końcowe demo.

### 53. Pełny protokół EN/PL: kolejny etap

- Przypominamy plan rozszerzeń modeli: GloVe EN, fastText EN/PL, osobne kodowanie P i H oraz modele transformerowe.
- Wdrażamy LIME, SHAP, IG i attention rollout w odpowiednich rodzinach modeli; rollout dotyczy transformerów.
- Docelowe próby XAI: SST-2 - 872, SNLI - 1000, PolEmo2.0-IN - 722, CDSC-E - 1000. Dla wolnych metod planujemy wspólną próbę 250 przykładów zawartą w większej próbie.
- Plan obejmuje kilka niezależnych treningów i dodatkowe powtórzenia metod losowych, żeby oddzielić zmienność modelu od zmienności wyjaśnień.
- Cztery osie ablacji to: agregacja ważności, punkt odniesienia IG, wyjaśnianie logitu lub prawdopodobieństwa oraz liczba kroków IG. Warianty ustalamy na walidacji, a pełną siatkę oceniamy w kolejnych etapach.

### 54. Podsumowanie

- Mamy przygotowane dane EN/PL, dwa poziomy modeli, wyniki i aplikację do ich przeglądania.
- Najważniejsze obserwacje: silny TF-IDF w sentymencie, silny baseline tylko hipotezy w NLI i poprawa macro-F1 BiLSTM na CDSC-E.
- Kolejne etapy sprawdzą już bezpośrednio jakość wyjaśnień: ich wierność, poprawność implementacji i związek z wykorzystywaniem hipotezy oraz przesłanki.
- Dziękujemy za uwagę i przechodzimy do pytań.
