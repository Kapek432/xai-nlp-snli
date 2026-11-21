# Spotkanie 3 - plan mówienia

## 1. Tytuł

**Główna myśl:** Przejście od fundamentu do pomiarów.

Przypominamy temat projektu i autorów. W poprzedniej prezentacji przedstawialiśmy dane, literaturę i modele bazowe; teraz pokazujemy wytrenowane modele oraz rzeczywiste wyniki metod XAI. Materiał obejmuje ocenę XAI czterech zbiorów.

**Uwaga do interpretacji:** Zapowiadamy rozdzielenie jakości modelu, poprawności obliczeń i wierności wyjaśnienia.

## 2. Plan prezentacji

**Główna myśl:** Sześć części wystąpienia.

Najpierw krótko przypominamy cel i stan prac. Następnie omawiamy jakość modeli, wspólny protokół metod XAI, kontrolę numeryczną IG i wyniki porównania. Następnie pokazujemy aktualizację aplikacji. Na końcu wskazujemy ograniczenia i zadania do domknięcia.

## 3. Od jakości predykcji do wierności wyjaśnień

**Główna myśl:** Pytania badawcze pozostają te same.

RQ1 dotyczy wierności, RQ2 poprawności implementacji, RQ3 zależności od hipotezy, a RQ4 powtarzalności obserwacji w zadaniach PL. Dzisiejsze dane dają częściowe odpowiedzi, przede wszystkim dla RQ2 i porównania metod. Nie mamy jeszcze kompletnej odpowiedzi na pytanie o ignorowanie przesłanki.

**Uwaga do interpretacji:** Wierność oznacza związek wyjaśnienia z zachowaniem modelu; nie jest tym samym co intuicyjna poprawność uzasadnienia.

## 4. Zakres dzisiejszego spotkania

**Główna myśl:** Zakres prezentacji obejmuje modele, kontrole i XAI wszystkich czterech zbiorów.

Podane liczby to powtórzenia określonych wariantów, nie liczba rodzajów sieci. BiLSTM: 3 warianty SST-2 + 6 SNLI + 2 PolEmo2 + 4 CDSC-E = 15 wariantów; każdy dla seedów 42, 43, 44, czyli 45 treningów końcowych. Transformery: po jednym dostrajanym modelu na każdy z 4 zbiorów i po 3 seedy, czyli 12 treningów. Szczegółowe rozpisanie pokazujemy na slajdach „Skąd 15 wariantów BiLSTM?” i „Skąd 12 treningów Transformerów?”.

Przedstawiamy jakość modeli i ocenę ich wyjaśnień dla SST-2, PolEmo2, SNLI i CDSC-E.

## 5. Jakość predykcji: pełne zbiory testowe

**Główna myśl:** Jakość predykcji liczymy na pełnym teście, a nie na próbie do wyjaśnień.

Accuracy i macro-F1 każdego wytrenowanego modelu obliczamy na całym teście właściwego zbioru: SST-2 na 872 przykładach, SNLI na 9824, PolEmo2 na 722 i CDSC-E na 1000. SST-2 wykorzystuje publiczną walidację GLUE w roli testu. Podane liczby są liczebnościami testu na jeden model.

Każdy z trzech końcowych seedów oceniamy na tych samych wejściach testowych. Potem liczymy średnią i SD z wyników trzech modeli.

**Uwaga do interpretacji:** Małe liczby 250 i 6 z kolejnego slajdu dotyczą oceny wyjaśnień, a nie obliczania jakości klasyfikacji na tym slajdzie.

## 6. XAI: na ilu wejściach porównujemy wyjaśnienia?

**Główna myśl:** Transformery porównujemy na 250 wspólnych wejściach testowych w każdym zbiorze. BiLSTM B badamy osobno na walidacji.

Pełne przebiegi szybszych metod mają 872 wejścia w SST-2, 722 w PolEmo2 oraz po 1000 w SNLI i CDSC-E. W porównaniach wszystkich metod zostaje 250 wspólnych wejść na zbiór: tekstów w zadaniu sentymentu i par przesłanka-hipoteza w NLI.

BiLSTM B to osobny eksperyment diagnostyczny na 12 różnych parach walidacyjnych: 6 z SNLI i 6 z CDSC-E. Te same pary są oceniane przez wiele modeli właściwego zbioru. Mamy 5 wariantów NLI: SNLI/scratch, SNLI/GloVe, SNLI/fastText, CDSC-E/scratch i CDSC-E/fastText. Każdy wariant ma 3 wytrenowane modele, po jednym na seed 42, 43 i 44, czyli 15 modeli. Dla każdego planujemy 6 wejść: 15 × 6 = 90 par model-wejście. To 90 ocen model-wejście dla wspomnianych 12 różnych par, a nie 90 różnych tekstów.

IG spełniło kryteria w 81 z tych 90 przypadków, a 9 jest niedostępnych. Na danym modelu porównujemy wszystkie metody na tych samych zaakceptowanych wejściach; zależnie od modelu zostaje od 3 do 6 wejść. Nie łączymy ich w jeden test na 81 niezależnych tekstach. Ilustracyjne wykresy B/fastText dla seeda 42 mają po 6 wejść osobno dla SNLI i CDSC-E.

**Uwaga do interpretacji:** Nie oceniamy całego projektu „na sześciu przykładach”. To tylko mała diagnostyka B; jakość modeli pochodzi z pełnych testów, a porównania XAI SST-2, PolEmo2, SNLI i CDSC-E ze wspólnych 250 wejść w każdym zbiorze.

## 7. Kontrola IG: czy możemy ufać policzonym wkładom?

**Główna myśl:** Zanim ocenimy wyjaśnienie, sprawdzamy, czy jego wartości zostały obliczone wystarczająco dokładnie.

Po co w ogóle diagnozujemy B? Wariant B koduje przesłankę i hipotezę osobno, a głowica łączy ich reprezentacje, różnicę bezwzględną i iloczyn. Kontrola na innej architekturze nie gwarantuje poprawności obliczeń dla B. Chcemy wykluczyć sytuację, w której słaby wynik wierności przypisalibyśmy metodzie IG, choć faktycznie porównujemy niedokładnie obliczone atrybucje. Kontrola numeryczna jest więc warunkiem dopuszczenia IG do tego porównania, a nie kolejnym testem jakości klasyfikatora.

IG sumuje ważone gradienty na drodze od punktu odniesienia do wejścia. Liczymy tylko skończoną liczbę punktów tej drogi, więc otrzymujemy przybliżenie. Wkład słowa może wyglądać wiarygodnie na kolorowej mapie, a mimo to zmieniać się po dokładniejszym całkowaniu. Dlatego osobno sprawdzamy zgodność własnej implementacji z Captum, zupełność oraz stabilność wkładów przy zwiększaniu liczby punktów.

Przykład rachunkowy: jeśli zmiana logitu wynosi 3, a suma wkładów 2,98, błąd sumy wynosi 0,02. To przekracza używany tutaj próg 0,01. Nawet suma równa 3 nie wystarcza: jeden wkład może być zawyżony, drugi zaniżony, a błędy mogą się znieść. Stąd dodatkowa kontrola zmian każdego słowa. Dokładne progi i drabinę punktów omawiamy w dalszej części prezentacji.

Niezaliczenie kontroli nie oznacza błędnej klasyfikacji. Oznacza brak zaakceptowanego wyniku numerycznego IG w przyjętym budżecie. W tej diagnostyce 5 przypadków nie spełniło kryteriów numerycznych, a 4 przekroczyły czas. Dla danego modelu wszystkie metody porównujemy na tej samej pozostałej podpróbie. Sama poprawność numeryczna nie dowodzi wierności ani zgodności z człowiekiem.

## 8. Dlaczego diagnostyka BiLSTM B obejmuje po 6 par?

**Główna myśl:** Sześć to rozmiar celowej próby do kontroli obliczeń, nie liczba przykładów wystarczająca do ogólnej oceny metod XAI.

Najpierw usuwamy powtórzone wejścia i porządkujemy niepuste pary walidacyjne według długości tokenizacji BiLSTM. Wybieramy sześć równomiernie rozmieszczonych rang, łącznie z najkrótszą i najdłuższą parą. Długość pary uwzględnia obie części i separator. Dobór nie korzysta z etykiety, poprawności predykcji ani wcześniejszego wyniku IG; nie wymusza też równowagi klas. Dzięki temu kontrola obejmuje różne długości, zamiast ograniczać się do kilku wygodnych krótkich zdań.

Rozmiar próby jest wyborem budżetu diagnostycznego. Nie ma matematycznej reguły, że sześć par wystarcza, ani analizy mocy uzasadniającej reprezentatywność. Każdy przypadek może wymagać do 4096 punktów całkowania, a limit wynosi 180 sekund. Dla 90 przypadków sam ten limit daje łącznie do 4,5 godziny, bez dodatkowych kosztów przygotowania. To wyjaśnia koszt kontroli, a nie stanowi pomiaru rzeczywistego czasu.

Trzy warianty SNLI i dwa CDSC-E, każdy z trzema seedami, dają 15 modeli. Każdy model otrzymuje te same sześć par swojego zbioru: 90 ocen, lecz 12 różnych par. Po akceptacji 81 ocen pozostaje od 3 do 6 wspólnych wejść na model. Wykresy B/fastText z seedem 42 pokazują po 6 par. Traktujemy je jako ilustrację zachowania tych modeli, bez uogólniania rankingu metod na populację. Główne porównania Transformerów nadal obejmują po 250 wspólnych wejść testowych w każdym zbiorze.

## 9. BiLSTM: reprezentacja tekstu i pary NLI

**Główna myśl:** Co faktycznie zmienia wariant B?

W A para jest jednym ciągiem i BiLSTM buduje wspólną reprezentację. W B ten sam enkoder osobno tworzy wektor przesłanki u i wektor hipotezy v. Głowica to końcowy klasyfikator, który przelicza otrzymane cechy na wyniki trzech klas NLI. Dostaje cztery bloki cech, bo ma oceniać relację między zdaniami, a nie wyłącznie treść każdego z nich.

- **u oraz v:** zachowują informacje o obu zdaniach. Ich kolejność pozwala rozróżnić przesłankę i hipotezę, co jest ważne, bo wynikanie nie jest relacją symetryczną.
- **|u - v|:** dla każdego wymiaru mówi, jak duża jest różnica między odpowiadającymi cechami obu zdań. Wartość bezwzględna zachowuje wielkość różnicy, a usuwa jej znak. Ten blok jest symetryczny, ale całe wejście głowicy nadal zachowuje role zdań dzięki osobnym u i v.
- **u ⊙ v:** mnoży odpowiadające cechy obu wektorów. Daje bezpośrednie interakcje między reprezentacjami: wartość iloczynu zależy od obu zdań jednocześnie. Nie jest to mnożenie słów ani dopasowanie słowo do słowa.

Dlaczego liczymy te dodatkowe bloki przed głowicą? W naszej implementacji głowica jest warstwą liniową. Gdyby dostała tylko sklejenie [u; v], wynik każdej klasy byłby sumą ważonych cech przesłanki i hipotezy. Nie miałaby jawnych iloczynów cech ani ich bezwzględnych różnic. Dodanie tych bloków udostępnia jej nieliniowe cechy porównania, mimo że sama końcowa warstwa pozostaje liniowa. Enkoder i wagi głowicy uczą się, które cechy są użyteczne do rozróżniania klas.

To wybór konstrukcji modelu, nie matematyczny wymóg dla każdego NLI. Wymiary u i v są wyuczonymi cechami, a nie gotowymi nazwanymi pojęciami. Mała różnica lub duży iloczyn same w sobie nie oznaczają wynikania ani sprzeczności. Sprawdzamy przydatność całego wariantu empirycznie.

Porównujemy inicjalizacje scratch, GloVe i fastText. Hiperparametry A i B wybieramy osobno w takim samym budżecie. Obserwowana różnica wyników dotyczy więc całego wariantu modelu, a nie dowodzi samodzielnej korzyści z jednego bloku cech.

**Uwaga do interpretacji:** Nie nazywamy B dowodem poprawnego rozumowania; lepszy wynik klasyfikacji nie wyklucza artefaktów.

## 10. Skąd 15 wariantów BiLSTM?

**Główna myśl:** Piętnaście to suma kombinacji zbioru, kodowania i embeddingów.

Dla SST-2 mamy jeden tekst i trzy inicjalizacje embeddingów: scratch, GloVe, fastText, więc 3 warianty. Dla SNLI mamy dwa sposoby kodowania pary, A i B, oraz te same trzy embeddingi: 2 × 3 = 6. PolEmo2 ma jeden tekst i dwa embeddingi, scratch oraz fastText: 2 warianty. CDSC-E ma A i B oraz dwa embeddingi: 2 × 2 = 4. Suma wynosi 3 + 6 + 2 + 4 = 15. GloVe wykorzystujemy tylko dla EN, dlatego PL nie ma trzeciej inicjalizacji.

Każdy z tych 15 wariantów powtarzamy z trzema seedami treningu: 42, 43 i 44. Otrzymujemy 15 × 3 = 45 treningów końcowych. Trzy seedy to trzy powtórzenia tej samej konfiguracji; nie tworzą trzech nowych architektur. Scratch oznacza embeddingi uczone od zera, GloVe i fastText określają źródło inicjalizacji.

**Uwaga do interpretacji:** Wariant to nie pojedynczy trening i nie pojedynczy zestaw hiperparametrów z siatki strojenia. Każdy wariant najpierw przechodzi osobny dobór ustawień.

## 11. Skąd 12 treningów Transformerów?

**Główna myśl:** Cztery zadania ze zbiorami razy trzy seedy dają dwanaście dostrojonych modeli.

Dostrajanie wykonujemy osobno dla każdego zbioru: DistilBERT dla SST-2, DistilBERT dla SNLI, HerBERT dla PolEmo2 i HerBERT dla CDSC-E. To cztery niezależne konfiguracje zadania i modelu, mimo że są tylko dwie nazwy bazowych architektur. Po doborze ustawień każdą konfigurację trenujemy z seedami 42, 43 i 44: 4 × 3 = 12 treningów końcowych.

Seed ustawia generator losowy, który wpływa m.in. na inicjalizację uczonych parametrów oraz tasowanie przykładów. Trzy powtórzenia pozwalają pokazać, czy wynik jest podobny przy innej losowości treningu. Nie są to trzy podziały cross-validation: zbiory treningowe, walidacyjne i testowe pozostają ustalone.

**Uwaga do interpretacji:** Dwa modele bazowe nie oznaczają dwóch wspólnych klasyfikatorów dla wszystkich zbiorów. Każdy zbiór ma własne dostrojone wagi.

## 12. Strojenie a treningi końcowe

**Główna myśl:** Próby strojenia wybierają ustawienia, a treningi końcowe mierzą wynik po tym wyborze.

Dla każdego wariantu BiLSTM sprawdzamy siatkę: hidden size 128/256, learning rate 0,001/0,0005, dropout 0,2/0,5 oraz batch size 32/64. Cztery niezależne osie po dwie wartości dają 2 × 2 × 2 × 2 = 16 prób. Przy 15 wariantach to 240 prób strojenia. Dla Transformerów sprawdzamy dwa tempa uczenia (0,00002/0,00005), dwa weight decay (0/0,01) oraz dwa limity długości wejścia zależne od zbioru. To 2 × 2 × 2 = 8 prób na zbiór, czyli 32 dla czterech zbiorów.

Wybieramy ustawienia według wyniku walidacyjnego: accuracy w EN i macro-F1 w PL. Nie wybieramy ich na teście. Następnie trenujemy wybraną konfigurację dla seedów 42, 43 i 44. Dlatego 45 treningów BiLSTM i 12 Transformerów nie obejmuje strojenia: to 57 końcowych modeli. Osobno mamy 240 + 32 = 272 próby doboru ustawień. Łącznie etap obejmuje 329 uruchomień treningowych, a zadania XAI są liczone jeszcze oddzielnie.

W tabelach wyników podajemy średnią i próbne odchylenie standardowe z trzech treningów końcowych, nie najlepszy seed. SD z treningów nie jest przedziałem ufności po przykładach.

**Uwaga do interpretacji:** Jedna próba strojenia lub trening końcowy może obejmować wiele epok. Liczby 16, 8, 45 i 12 nie są liczbami epok ani zadań XAI.

## 13. BiLSTM: wyniki testowe EN

**Główna myśl:** W EN korzyść z B jest wyraźna w badanych wariantach.

Dla SST-2 wyniki embeddingów są dość bliskie; fastText i scratch osiągają około 84% macro-F1. W SNLI najlepszy średni wynik zbadanych BiLSTM ma B/GloVe: 74,66%. Wszystkie warianty B przewyższają odpowiadające im A. Różnice średniego macro-F1 wynoszą 6,05 p.p. dla fastText, 9,41 p.p. dla GloVe i 7,54 p.p. dla scratch. To porównanie całych wariantów, których hiperparametry dobierano osobno w tym samym budżecie; nie izoluje wpływu pojedynczej operacji. Liczba parametrów uwzględnia embeddingi i może się różnić po doborze rozmiaru modelu.

**Uwaga do interpretacji:** Nie wybieramy modelu po wyniku testu; tabela opisuje zaplanowane konfiguracje i ich końcowe pomiary.

## 14. BiLSTM: wyniki testowe PL

**Główna myśl:** Na CDSC-E wariant B wyraźnie przewyższa A przy obu inicjalizacjach embeddingów.

Najpierw porównujemy A i B przy tym samym rodzaju embeddingów. Dla fastText macro-F1 rośnie z 52,85% do 79,17%, czyli o 26,33 p.p. Dla scratch rośnie z 58,85% do 84,46%, czyli o 25,61 p.p. Różnice obliczono na niezaokrąglonych wynikach, dlatego mogą odbiegać o 0,01 p.p. od odejmowania wartości widocznych w tabeli. Rośnie również accuracy: o 10,47 p.p. dla fastText i 13,63 p.p. dla scratch. To główny wniosek tego slajdu: przewaga B jest duża w obu zbadanych konfiguracjach CDSC-E, a nie tylko przy jednym rodzaju embeddingów.

Dopiero potem omawiamy inicjalizację embeddingów. Na CDSC-E B/scratch ma wyższe macro-F1 niż B/fastText. Na PolEmo2 przewagę ma fastText nad scratch. W PolEmo2 nie porównujemy A/B, ponieważ to klasyfikacja pojedynczego tekstu, a nie relacji dwóch zdań. Nie ma więc jednej najlepszej inicjalizacji we wszystkich zadaniach.

**Uwaga do interpretacji:** To duża zaobserwowana różnica jakości wariantów po osobnym strojeniu w takim samym budżecie, a nie wynik testu istotności ani izolowany dowód korzyści z pojedynczego bloku cech. Nie przypisujemy różnicy samemu językowi polskiemu.

## 15. NLI: różnica B minus A

**Główna myśl:** Różnice liczymy po tych samych seedach.

Od wyniku B odejmujemy wynik A osobno dla seedów 42, 43 i 44, a dopiero potem obliczamy średnią i SD. Wszystkie pięć średnich różnic jest dodatnich. W SNLI to około 6-9 p.p., a w CDSC-E około 26 p.p. Pozostaje to porównaniem całych wariantów po strojeniach.

**Uwaga do interpretacji:** Nie odejmujemy odchyleń standardowych i nie ogłaszamy istotności statystycznej na podstawie samych średnich.

## 16. Transformery: wyniki testowe EN/PL

**Główna myśl:** Wszystkie modele transformerowe są już wytrenowane.

DistilBERT wykorzystujemy dla EN, HerBERT dla PL. W każdym zadaniu ich średnie macro-F1 przewyższa wszystkie badane warianty BiLSTM. Na CDSC-E trzeba patrzeć również na macro-F1, ponieważ accuracy zawyża wrażenie jakości przy dominującej klasie neutralnej.

**Uwaga do interpretacji:** Wyższa jakość predykcji nie oznacza automatycznie bardziej wiernych wyjaśnień.

## 17. Transformer a najlepszy model bez Transformera

**Główna myśl:** Transformery przewyższają najwyższy odnotowany wynik bez Transformera w każdym zbiorze pod względem średniego macro-F1.

**Jak czytać wykres:** Dla każdego zbioru zestawiamy dwie średnie testowe. Zielony słupek to DistilBERT w EN lub HerBERT w PL. Szary to najlepszy pod względem średniego testowego macro-F1 wariant BiLSTM w danym zbiorze. Jego nazwę zapisano po lewej, pod nazwą zbioru. Oś zaczyna się od zera i pokazuje macro-F1 w procentach. Czarne kreski oznaczają odchylenie standardowe z trzech końcowych treningów, nie 95-procentowe przedziały ufności. Kolumna po prawej pokazuje różnicę średnich w punktach procentowych.

**Co dokładnie porównujemy:** SST-2: DistilBERT 90,13% wobec BiLSTM/fastText 84,24%, różnica +5,89 p.p. SNLI: DistilBERT 83,64% wobec BiLSTM B/GloVe 74,66%, +8,98 p.p. PolEmo2: HerBERT 88,74% wobec BiLSTM/fastText 78,94%, +9,80 p.p. CDSC-E: HerBERT 90,68% wobec BiLSTM B/scratch 84,46%, +6,22 p.p. Różnice liczono przed zaokrągleniem wartości.

**Dlaczego takie modele bez Transformera:** Sprawdzono wszystkie 15 wariantów BiLSTM oraz zapisane wyniki pełnych testów wcześniejszych baseline’ów, w tym TF-IDF z regresją logistyczną. Najwyższą podaną wartość macro-F1 ma w każdym zbiorze wskazany wariant BiLSTM. Kryterium jest tutaj macro-F1, a nie accuracy; nie zmieniamy metryki między zbiorami. Wariant wygrywający w accuracy nie musi być ten sam, zwłaszcza przy nierównych klasach.

**Jak rozumieć „najlepszy”:** To opisowe wskazanie najwyższej zaobserwowanej średniej na teście wśród zbadanych wariantów. Nie jest nową procedurą wyboru modelu ani niezależnym potwierdzeniem, że taki wariant będzie zawsze najlepszy na kolejnych danych. Hiperparametry każdego zaplanowanego wariantu wybierano na walidacji; ten slajd jedynie podsumowuje gotowe wyniki testowe. Nie zmieniamy zapisanych selekcji ani nie trenujemy nic ponownie.

**Wniosek:** Przewaga Transformerów utrzymuje się po porównaniu z najmocniejszym raportowanym wynikiem bez Transformera, a nie tylko ze starszym, słabszym modelem bazowym. Największa różnica średnich występuje w PolEmo2, a najmniejsza w SST-2. To obserwacja z tych eksperymentów, nie izolowany efekt języka, architektury lub pretrainingu.

**Przejście:** Lepsza jakość predykcji nie mówi jeszcze, czy metoda XAI wiernie opisuje model. Dlatego przechodzimy do wspólnego protokołu porównania wyjaśnień.

## 18. Jak porównujemy metody XAI?

**Główna myśl:** Każda metoda wskazuje ważne słowa. Sprawdzamy jej ranking, mierząc reakcję tego samego modelu po zmianie tekstu.

**Propozycja do powiedzenia:** Wyobraźmy sobie recenzję „Świetna obsługa i pyszne jedzenie”. Model przewiduje klasę pozytywną. Załóżmy, że IG najwyżej ocenia słowo „świetna”, a LIME słowo „pyszne”. W dwóch osobnych próbach usuwamy po jednym wskazanym słowie i sprawdzamy, o ile spada prawdopodobieństwo klasy pozytywnej. Możemy też zostawić po jednym wskazanym słowie i zobaczyć, ile z pierwotnego wyniku się utrzymuje. To przykładowy tekst i hipotetyczne rankingi.

**Szczegóły do pytań**

**Co porównujemy?** Każda metoda tworzy ranking ważności słów, ale dochodzi do niego w inny sposób:

- **IG:** sumuje gradienty wzdłuż drogi od reprezentacji odniesienia do badanego wejścia.
- **Gradient × wejście:** wykorzystuje gradient w punkcie badanego wejścia i mnoży go przez jego reprezentację; nie całkuje po ścieżce jak IG.
- **Okluzja:** usuwa albo maskuje pojedyncze słowo i sprawdza zmianę wyniku klasy docelowej.
- **LIME:** tworzy perturbacje tekstu i dopasowuje lokalny model przybliżający odpowiedzi klasyfikatora.
- **SHAP:** szacuje wkład słowa na podstawie zmian predykcji przy różnych zestawach dostępnych słów. W naszym kodzie korzystamy z PermutationExplainer, nie z wcześniej planowanego Partition.
- **Losowe ważności:** tworzą punkt odniesienia. Sprawdzamy, czy badana metoda wybiera fragmenty lepiej niż losowy ranking.
- **Attention rollout:** łączy informacje z macierzy uwagi kolejnych warstw Transformera. Sam ranking nie zależy od wybranej klasy; tę samą klasę co dla innych metod zachowujemy dopiero w ocenie perturbacyjnej.

**Stała klasa docelowa.** Wyjaśniamy decyzję modelu na oryginalnym tekście, nie etykietę wzorcową. Jeżeli model przewidział sentyment pozytywny, podczas usuwania słów nadal śledzimy prawdopodobieństwo klasy pozytywnej. Nawet jeśli po perturbacji wygra klasa negatywna, nie przełączamy celu. Inaczej porównywalibyśmy różne decyzje przed zmianą i po niej. Dzięki temu możemy wyjaśniać również błędne predykcje.

**Wspólne słowa i pozycje.** Transformery mogą dzielić słowo na podsłowa, dlatego przenosimy ich atrybucje do wspólnych jednostek w tekście źródłowym. Rozróżniamy konkretne wystąpienia: to samo słowo dwa razy w tekście to dwie pozycje. Ocena dotyczy treści widocznej dla modelu po ograniczeniu długości wejścia. W NLI uwzględniamy zarówno przesłankę, jak i hipotezę, zachowując informację, z którego zdania pochodzi słowo. Wszystkie metody wybierają więc z tego samego zestawu pozycji.

**Dwa rodzaje seedów.** Seedy 42/43/44 dotyczą treningu i dają różne wyuczone wagi. Seedy 101/102/103 dotyczą losowości metody wyjaśniania, np. próbkowania perturbacji LIME, permutacji SHAP lub losowego rankingu. Pozwala to oddzielić zmienność modelu od zmienności wyjaśniacza dla ustalonego modelu. Metod deterministycznych nie powtarzamy trzy razy przy identycznych warunkach.

**Dlaczego nie porównujemy surowych liczb atrybucji?** W pokazanej konfiguracji IG i gradient × wejście odnoszą się do logitu, czyli wyniku przed przeliczeniem na prawdopodobieństwo. Metody perturbacyjne pracują na prawdopodobieństwie, a rollout ma własną skalę uwagi. Wartość 0,2 z jednej metody nie oznacza tego samego co 0,2 z innej. Porównujemy więc zachowanie modelu po zabraniu lub pozostawieniu wskazanych słów, przy tym samym odsetku słów i sposobie perturbacji. Do tego służą comp. i suff. wyjaśniane na slajdzie „Jak mierzymy wierność wyjaśnień?”.

**Uwaga do interpretacji:** Wspólny protokół umożliwia porównanie metod, ale nie gwarantuje, że ich rankingi są wierne. Szczególnie attention rollout nie jest sam w sobie wyjaśnieniem przyczynowym konkretnej klasy. Kontrolę poprawności obliczeń i pomiar wierności omawiamy oddzielnie.

## 19. IG: od punktu odniesienia do wkładu słowa

**Główna myśl:** IG przypisuje wkłady do zmiany wyniku względem wybranego odniesienia.

Zaczynamy od intuicji, bez testów i progów. Model przetwarza wektory słów, czyli embeddingi. Wybieramy punkt odniesienia x′: na pozycjach treści podstawiamy embedding PAD, zachowując długość wejścia, tokeny strukturalne i przynależność do przesłanki lub hipotezy. PAD jest tu konkretnym wektorem odniesienia; nie oznacza, że przekazujemy modelowi pusty tekst albo usuwamy te pozycje z obliczeń.

Następnie przesuwamy wektory od odniesienia do rzeczywistego wejścia x. W połowie drogi są to pośrednie wektory, a nie zdanie z połową dopisanych słów. Gradient mówi, jak mała zmiana reprezentacji wpływa na wynik wybranej klasy. IG zbiera te gradienty wzdłuż drogi i uwzględnia różnicę między wejściem a odniesieniem. Wkłady wymiarów i podsłów agregujemy do słów według wspólnej reguły.

Wyjaśniamy ustaloną klasę c przewidzianą na oryginalnym wejściu. W tej diagnostyce F_c to logit tej klasy: surowy wynik przed przeliczeniem na prawdopodobieństwo. Wkłady są względne wobec wybranego punktu odniesienia. Samo PAD nie jest gwarantowanym semantycznie neutralnym zdaniem.

**Przejście:** Skoro obliczamy wkłady do zmiany wyniku, najpierw sprawdźmy, czy ich suma odtwarza tę zmianę.

**Uwaga do interpretacji:** To objaśnienie IG i wyboru odniesienia. Kontrole na kolejnych slajdach dotyczą konkretnej diagnostyki BiLSTM B.

## 20. Kontrola 1: czy suma wkładów się zgadza?

**Główna myśl:** Suma atrybucji powinna odtwarzać różnicę logitu między wejściem a odniesieniem.

Czytamy wzór od środka. x to reprezentacja rzeczywistego wejścia, x′ to reprezentacja odniesienia, a F_c oznacza logit ustalonej klasy. Różnica F_c(x) - F_c(x′) mówi, o ile zmienił się wynik modelu. a_i to policzony wkład danej cechy, a suma a_i zbiera wszystkie wkłady. Wartość bezwzględna różnicy tych dwóch liczb to błąd zupełności ε.

Przykład wyłącznie rachunkowy: F_c(x′) = 2, F_c(x) = 5. Zmiana wynosi 3, więc oczekujemy sumy wkładów równej 3. Jeżeli obliczone atrybucje sumują się do 2,98, rozbieżność wynosi |2,98 - 3| = 0,02. Nie jest to 2% ani zmiana prawdopodobieństwa o 0,02: jednostką jest logit. W naszym protokole próg wynosi 0,01, więc taki błąd nie spełniłby tego kryterium na danej rozdzielczości.

Idealna własność IG dotyczy całki. W kodzie całkę przybliżamy skończoną liczbą punktów, więc sprawdzamy wielkość pozostałego błędu. Niewielki ε jest przydatną kontrolą obliczeń, ale nie wystarcza. Dwa słowa mogą mieć błędy przeciwnych znaków, które znikną po zsumowaniu, mimo że poszczególne wkłady i ranking są niedokładne.

**Przejście:** Dlatego oprócz sumy porównujemy również atrybucje z drugim sposobem implementacji.

**Uwaga do interpretacji:** Przykład 2 → 5 i suma 2,98 objaśniają wzór; nie są pomiarem z naszych modeli ani dowodem jakości wyjaśnień.

## 21. BiLSTM B: czy nasze IG zgadza się z Captum?

**Główna myśl:** Zgodność z Captum sprawdza implementację w identycznie ustawionym obliczeniu.

Captum jest biblioteką zawierającą implementację IG. Porównujemy ją z naszą implementacją, aby wychwycić różnice w kodzie. Taki test ma sens tylko wtedy, gdy obie dostają ten sam model, te same embeddingi wejścia i odniesienia, tę samą klasę docelową, precyzję oraz ten sam sposób przybliżenia całki. Inny punkt odniesienia lub schemat całkowania mógłby dawać inny wynik mimo poprawnego kodu.

**Co oznacza tu „Gauss”?** Chodzi o kwadraturę Gaussa-Legendre’a, czyli matematyczną metodę przybliżania całki. IG wymaga zebrania gradientów wzdłuż całej drogi od wektorów odniesienia do rzeczywistych embeddingów. Komputer nie oblicza gradientu w nieskończenie wielu miejscach tej drogi, więc wybieramy skończoną liczbę punktów i przybliżamy całkę ich ważoną sumą.

Można myśleć o tym jak o szacowaniu pola pod krzywą: zamiast znać każdy punkt krzywej, odczytujemy wartości w wybranych miejscach i nadajemy im odpowiedni udział w wyniku. W metodzie Gaussa-Legendre’a miejsca pomiarów oraz współczynniki ich ważenia wynikają z ustalonej reguły matematycznej. Punkty nie tworzą zwykłej równomiernej siatki. Przy tej samej liczbie punktów obie implementacje korzystają z odpowiadających sobie miejsc i wag, dzięki czemu porównujemy ten sam sposób przybliżenia całki.

W naszym porównaniu 256 punktów oznacza 256 miejsc na drodze od odniesienia do wejścia, w których liczymy gradient. Współczynnik wagi mówi, z jakim udziałem dany gradient trafia do sumy. Są to wagi reguły całkowania, a nie uczone parametry sieci. Nie trenujemy modelu, nie zmieniamy jego wag i nie dodajemy 256 tekstów: obliczamy wyjaśnienie pojedynczego wejścia dla ustalonego modelu.

Dlaczego używamy takiego schematu? Pozwala przybliżyć całkę z określonym budżetem obliczeń. Nie zakładamy jednak, że sam wybór Gaussa zapewnia dokładny wynik w każdej sieci. Dlatego dalej sprawdzamy zupełność i stabilność przy zwiększaniu liczby punktów.

Maksymalna różnica surowych atrybucji wyniosła około 3,98 × 10⁻⁹. Oznacza to praktycznie zgodne wyniki obu implementacji przy tym konkretnym ustawieniu. Nie mylimy tej różnicy z błędem zupełności z poprzedniego slajdu: tam porównywaliśmy sumę z różnicą logitów, tutaj porównujemy atrybucje dwóch implementacji.

Obie implementacje mogą zgodnie przybliżać całkę zbyt małą liczbą punktów. Dlatego zgodność przy 256 nie kończy kontroli. Nie twierdzimy też, że Captum porównywano na wszystkich 512, 1024, 2048 i 4096 punktach.

**Przejście:** Teraz zwiększamy liczbę punktów i sprawdzamy, czy wynik przestaje się istotnie zmieniać.

**Uwaga do interpretacji:** Zgodność implementacji nie oznacza jeszcze zbieżności przybliżenia ani wierności rankingu słów.

## 22. BiLSTM B: czy wynik IG stabilizuje się?

**Główna myśl:** Akceptujemy wynik dopiero po sprawdzeniu sumy i stabilności poszczególnych wkładów.

Korzystamy z kolejnych rozdzielczości: 256, 512, 1024, 2048 i 4096 punktów Gaussa. Więcej punktów oznacza gęstsze przybliżenie całki, a nie trening modelu na większej liczbie danych. Porównujemy dwie ostatnie rozdzielczości i sprawdzamy dwa główne warunki jednocześnie.

Pierwszy warunek to zupełność: bezwzględny błąd sumy wkładów względem zmiany logitu musi wynosić najwyżej 0,01 na obu ostatnich poziomach. Drugi to stabilność: porównujemy wkład każdego słowa między tymi poziomami i bierzemy największą bezwzględną różnicę. Musi być nie większa niż 0,001. Dzięki temu nie ograniczamy się do sprawdzenia samej sumy, w której błędy mogłyby się znosić.

**Przykład ze slajdu:** Jeżeli wkład jednego słowa wynosi 0,1200 przy 512 punktach i 0,1208 przy 1024, zmiana wynosi 0,0008 i mieści się w progu 0,001. Para przechodzi sprawdzenie stabilności, gdy w progu mieści się zmiana każdego słowa. Liczby służą do objaśnienia rachunku.

Przykładowo para 512/1024 może być pierwszą akceptowaną parą, bo protokół wymaga co najmniej 1024 punktów na dokładniejszym poziomie. Jeśli warunki nie przechodzą, próbujemy 2048, a potem 4096. Zatrzymujemy się przy pierwszej parze spełniającej kryteria i pozostałe kontrole. Cały przypadek ma limit 180 sekund; timeout oznacza brak dostępnego IG, a nie zerowe atrybucje.

Pozostałe kontrole obejmują zgodność wyjściowego logitu przy zmianie precyzji obliczeń oraz sprawdzenie gradientu przez małe zaburzenie wejścia. Ich zadaniem jest wychwycenie dodatkowych problemów numerycznych. Progi i drabina są naszym ustalonym protokołem diagnostycznym dla BiLSTM B, nie uniwersalną receptą dla dowolnego modelu. Stabilność między dwoma przybliżeniami jest kontrolą empiryczną, nie ścisłym dowodem błędu całki.

**Przejście:** Po tych kontrolach możemy pokazać, dla ilu przypadków mamy zaakceptowane wyjaśnienie: 81 z 90 par model-wejście.

**Uwaga do interpretacji:** Również zaakceptowany wynik numeryczny wymaga osobnej oceny wierności metodami perturbacyjnymi.

## 23. BiLSTM B: dostępność zaakceptowanych IG

**Główna myśl:** Braki IG są częścią wyniku.

Z 90 zaplanowanych przypadków model-wejście, opartych na 12 różnych parach walidacyjnych, zaakceptowano 81. Pięć nie przeszło kryteriów numerycznych, cztery przekroczyły limit 180 sekund. Dostępność jest nierówna między wariantami, szczególnie dla SNLI/scratch. Porównania ograniczamy do tych samych zaakceptowanych wejść dla wszystkich metod danego modelu.

**Uwaga do interpretacji:** Nie zastępujemy braków zerowymi atrybucjami. Wyniki po wykluczeniu przypadków są warunkowe i wykluczenia mogą być systematyczne.

## 24. Dlaczego kontrola IG może się nie powieść?

**Główna myśl:** Niepowodzenie mówi o obliczeniu IG w konkretnym budżecie, nie o błędnej predykcji modelu.

Pierwsza możliwość to niedostateczna rozdzielczość całkowania. Gradient może zmieniać się szybko na krótkim odcinku drogi od PAD do rzeczywistego embeddingu. Skończony zbiór punktów może nie uchwycić takiej zmiany. Po zwiększeniu ich liczby suma atrybucji lub wkład pojedynczego słowa nadal może przekraczać ustalone tolerancje. To nie oznacza, że matematyczna własność zupełności IG przestała obowiązywać; jej przybliżenie numeryczne nie osiągnęło wymaganej dokładności.

Druga możliwość wiąże się z konstrukcją B. W cechach głowicy występuje |u-v|. Dla pojedynczej składowej funkcja |z| ma pochodną -1 po lewej stronie zera i +1 po prawej. Jeżeli wzdłuż drogi IG dana składowa u-v przechodzi przez zero, może powstać załamanie pochodnej. To może utrudniać całkowanie. Samo występowanie abs nie dowodzi jednak, że właśnie ono spowodowało pięć niezaliczonych przypadków. Nie ustaliliśmy przyczyny osobno dla każdego z nich.

Trzecia sytuacja to przekroczenie limitu 180 sekund. Więcej punktów oznacza więcej obliczeń gradientu, a dłuższe sekwencje zwykle podnoszą ich koszt. Timeout nie dowodzi niezbieżności: obliczenie zakończono bez rozstrzygnięcia w przyjętym czasie. Większy budżet mógłby pomóc, ale nie gwarantuje zaliczenia. Dla wyników tej prezentacji zachowujemy zapisane 5 niepowodzeń numerycznych i 4 timeouty oraz porównanie metod na wspólnych zaakceptowanych wejściach.

## 25. Jak mierzymy wierność wyjaśnień?

**Główna myśl:** Dwie metryki odpowiadają na różne pytania.

Comprehensiveness: zabieramy wybrane słowa i pytamy, jak mocno spadło prawdopodobieństwo pierwotnej klasy. Sufficiency: zostawiamy wybrane słowa i pytamy, czy wystarczą do podtrzymania decyzji. Dla pierwszej metryki wyżej jest lepiej, dla drugiej niżej. Nie zmieniamy celu po perturbacji i nie obcinamy ujemnych wartości.

**Uwaga do interpretacji:** Delete usuwa słowa, a mask pozostawia znaczniki w ich miejscach. W modelu BiLSTM jest to <unk>, a nie specjalny token Transformerów.

## 26. SST-2 / DistilBERT: usuwanie słów

**Główna myśl:** W tym ustawieniu LIME i SHAP wyraźnie przewyższają losowy ranking w obu metrykach.

**Jak czytać wykres:** Każda linia oznacza jedną metodę. Na osi X jest odsetek słów wybranych według jej rankingu: 1, 5, 10, 20 albo 50%. Na osi Y jest średnia różnica prawdopodobieństwa pierwotnej klasy w punktach procentowych, a nie accuracy ani macro-F1. Lewy panel pokazuje spadek po usunięciu wybranych słów: większy comp. jest pożądany. Prawy pokazuje spadek po pozostawieniu tylko tych słów: mniejsza suff. jest pożądana. Porównujemy metody przy tym samym k, a nie np. jedną przy 5%, a inną przy 50%.

Półprzezroczyste pasma opisują niepewność średniej przy ponownym losowaniu tekstów. W bootstrapie 1000 razy losujemy ze zwracaniem z tej samej próby i przeliczamy średnią. Nie trenujemy przy tym nowych modeli. Przedział dotyczy osobnego punktu krzywej, a nie jednoczesnej gwarancji dla całej linii.

**Co widać:** Przy 20% comp. LIME wynosi 63,68 p.p., SHAP 63,27, okluzji 53,51, IG 51,40, a random 12,75. Suff. LIME i SHAP wynosi odpowiednio 0,78 i 0,94 p.p., IG 1,97, a random 32,66. To korzystniejszy układ dla LIME i SHAP: usunięcie wskazanych przez nie słów mocno obniża prawdopodobieństwo, a pozostawienie tylko ich odtwarza je z małym średnim spadkiem. Zestawienie z random pokazuje, że nie chodzi wyłącznie o efekt usunięcia dowolnego fragmentu tekstu.

**Wniosek:** Dla pokazanego checkpointu i wspólnych 250 tekstów LIME oraz SHAP dają przy 20% korzystniejsze średnie obu metryk niż ranking losowy. Mała różnica LIME-SHAP nie uzasadnia ogłoszenia jednej z nich ogólnie najlepszą. Sam wzrost comp. przy usuwaniu coraz większej liczby słów również nie dowodzi poprawy jakości metody: zmienia się siła interwencji.

**Uwaga do interpretacji:** Pasma to punktowe, warunkowe 95-procentowe przedziały bootstrap po tekstach. Nie obejmują zmienności między treningami i nie są testem całych krzywych. 20% jest wspólnym progiem ilustracyjnym, nie dobranym na teście optimum.

## 27. SST-2 / DistilBERT: maskowanie słów

**Główna myśl:** Ten sam ranking otrzymuje inne wartości wierności po zmianie usuwania na maskowanie.

**Jak czytać wykres:** Osie i kierunki są takie same jak poprzednio. Zachowujemy te same 250 tekstów, checkpoint i wyjaśnienia. Zmieniamy wyłącznie interwencję w ocenie: zamiast wycinać wybrane słowa, zastępujemy je znacznikiem modelu. Maskowanie zachowuje pozycje, ale tworzy inne wejście niż fizyczne usunięcie treści.

**Co widać:** Przy 20% comp. LIME spada z 63,68 do 56,44 p.p., a SHAP z 63,27 do 55,85. IG zmienia się z 51,40 do 49,53, a okluzja z 53,51 do 47,48. Dla IG i okluzji zmienia się nawet kolejność średnich comp. w tym progu. Nadal widzimy korzystniejsze średnie LIME i SHAP niż random, ale wielkości efektów są inne.

**Jak rozumieć ujemną sufficiency:** Przy 20% średnia suff. wynosi -0,30 p.p. dla LIME, -0,80 dla SHAP i -0,25 dla IG. To nie ujemne prawdopodobieństwo. Oznacza, że po pozostawieniu wybranych słów i zamaskowaniu reszty prawdopodobieństwo pierwotnej klasy jest średnio nieco wyższe niż na pełnym wejściu. Sama mała ujemna średnia nie jest dowodem przewagi statystycznej ani naturalności perturbowanego tekstu.

**Wniosek:** Wynik comp./suff. należy raportować razem ze sposobem perturbacji. Nie traktujemy delete i mask jako dwóch zamiennych etykiet tego samego pomiaru; badamy reakcję modelu na dwie różne interwencje.

**Uwaga do interpretacji:** Również tutaj pasma są punktowe i warunkowe względem modelu oraz seeda metody. Nie wyprowadzamy uniwersalnego rankingu z jednego progu i checkpointu.

## 28. PolEmo2 / HerBERT: usuwanie słów

**Główna myśl:** Przy usuwaniu 20% słów LIME ma najwyższe comp., a SHAP najniższe suff. na pokazanym checkpointcie.

**Jak czytać wykres:** Porównujemy siedem metod na tych samych 250 tekstach testowych PolEmo2-IN. W pełnych wynikach jest 39 zadań dla modeli 42/43/44 i losowych metod 101/102/103. Na slajdzie pokazujemy model 42 oraz seed metody 101. Lewy panel to spadek prawdopodobieństwa pierwotnej klasy po usunięciu wybranych słów, więc więcej oznacza silniejszą reakcję. Prawy panel to spadek po pozostawieniu tylko wybranych słów, więc mniej oznacza lepsze zachowanie wyniku klasy. Pasma przedstawiają punktowe CI 95% z 1000 losowań tekstów, warunkowe względem checkpointu i seeda metody.

**Odczyt przy 20%:** Comp. LIME wynosi 51,61 p.p., SHAP 45,94, okluzji 45,48, IG 37,96 i random 8,32. Dla suff. kolejność jest inna: SHAP 2,42 p.p., LIME 7,11, IG 7,63, okluzja 13,57 i random 35,77. LIME oraz SHAP mają korzystniejsze średnie obu miar niż random. Gradient × wejście ma comp. 8,09 p.p., a attention rollout 9,00, czyli średnie bliskie random w tym progu.

**Wniosek:** Ranking zależy od pytania: LIME wskazuje słowa, których usunięcie najmocniej obniża wynik, a fragmenty wybrane przez SHAP najlepiej zachowują go po odrzuceniu reszty. Dotyczy to tego modelu i progu. Nakładanie się przedziałów i wielokrotne porównania ograniczają wnioski o drobnych różnicach.

**Uwaga do interpretacji:** Nie kopiujemy wyniku lub wniosku z SST-2. Przy zestawieniu delete/mask zachowujemy te same wyjaśnienia, wejścia i checkpoint.

## 29. PolEmo2 / HerBERT: maskowanie słów

**Główna myśl:** Maskowanie zmienia wartości i kolejność metod nawet przy tych samych tekstach oraz rankingach słów.

**Jak czytać wykres:** Zachowujemy te same 250 tekstów, model 42 i seedy metod 101. Zmieniamy interwencję ewaluacyjną: wybrane słowa lub ich dopełnienie zastępujemy maską modelu zamiast fizycznie usuwać. Rankingi LIME, SHAP i okluzji nadal pochodzą z wyjaśnień budowanych przez usuwanie. Maskowanie jest tu sposobem pomiaru comp./suff., a nie ponownym obliczeniem wyjaśnień.

**Odczyt przy 20%:** Comp. okluzji wynosi 42,67 p.p., LIME 41,44, SHAP 39,99, IG 35,32 i random 5,58. LIME spada z 51,61 do 41,44 p.p., a okluzja z 45,48 do 42,67, więc kolejność tych dwóch średnich odwraca się. Suff. SHAP rośnie z 2,42 do 10,29 p.p., IG z 7,63 do 10,91, a LIME z 7,11 do 18,34. IG wyprzedza teraz LIME w suff. Random ma 53,89 p.p.

**Wniosek:** Wartości wierności i kolejność średnich zależą od perturbacji. Nie ma jednej metody prowadzącej w obu metrykach i obu interwencjach przy tym progu. Pasma są punktowe i warunkowe, więc niewielka różnica SHAP-IG nie wystarcza do wniosku o ogólnej przewadze.

**Uwaga do interpretacji:** Nie kopiujemy wyniku lub wniosku z SST-2. Przy zestawieniu delete/mask zachowujemy te same wyjaśnienia, wejścia i checkpoint.

## 30. SNLI / DistilBERT: usuwanie słów

**Główna myśl:** Przy usuwaniu 20% słów LIME ma najwyższe comp., a SHAP najniższe suff.

**Jak czytać wykres:** Siedem metod porównujemy na tych samych 250 parach przesłanka-hipoteza z testu SNLI. Pełna analiza obejmuje 39 zadań: 18 na 1000 parach i 21 na 250 parach. Do porównania wszystkie sprowadzamy do wspólnych 250. Pokazujemy trening 42 i seed metod losowych 101. Pasma to punktowe 95-procentowe przedziały bootstrap z 1000 losowań par, warunkowe względem modelu i seeda metody.

**Odczyt przy 20%:** Po usunięciu słów wskazanych przez LIME prawdopodobieństwo pierwotnej klasy spada średnio o 92,03 p.p., dla SHAP o 86,40 p.p., a dla rankingu losowego o 21,44 p.p. Po zachowaniu wyłącznie wybranych słów spadek wynosi 7,75 p.p. dla SHAP, 15,87 p.p. dla LIME i 55,00 p.p. dla rankingu losowego. Przy tym progu LIME i SHAP prowadzą w swoich metrykach we wszystkich dziewięciu zestawieniach seedów. Zestawienia korzystają z tych samych par i współdzielą wyniki metod deterministycznych.

## 31. SNLI / DistilBERT: maskowanie słów

**Główna myśl:** Przy maskowaniu LIME i SHAP mają niemal identyczne suff. dla pokazanego modelu i seeda.

**Jak czytać wykres:** Zostają te same pary, checkpoint i rankingi słów. Zmieniamy interwencję ewaluacyjną. W comp. maskujemy wskazane słowa, a w suff. maskujemy wszystkie pozostałe.

**Odczyt przy 20%:** Comp. LIME zmienia się z 92,03 na 87,52 p.p., a SHAP z 86,40 na 80,22 p.p. Suff. LIME spada z 15,87 do 7,43 p.p., podczas gdy suff. SHAP zmienia się z 7,75 na 7,53 p.p. Ranking losowy osiąga comp. 19,01 p.p. i suff. 51,00 p.p. LIME ma najwyższe comp. we wszystkich dziewięciu zestawieniach seedów. W suff. SHAP prowadzi w sześciu, a LIME w trzech. Różnica 0,10 p.p. na wykresie jest opisem średnich dla jednego ustawienia.

## 32. CDSC-E / HerBERT: usuwanie słów

**Odczyt przy 20%:** Na 250 wspólnych parach testowych comp. LIME wynosi 64,95 p.p., SHAP 59,09, a rankingu losowego 12,46. Suff. IG wynosi 9,96 p.p., SHAP 11,98, LIME 13,49 i rankingu losowego 30,62.

**Seedy:** Wykres pokazuje trening 42 i seed metod losowych 101. W dziewięciu zestawieniach seedów LIME prowadzi w comp. za każdym razem, a w suff. prowadzi IG w sześciu i SHAP w trzech. Zestawienia współdzielą pary i wyniki metod deterministycznych. Pasma są punktowymi, warunkowymi CI 95% z 1000 losowań par.

## 33. CDSC-E / HerBERT: maskowanie słów

**Odczyt przy 20%:** Na tych samych parach i rankingach comp. LIME spada z 64,95 do 53,46 p.p., a comp. SHAP z 59,09 do 48,33. Suff. IG rośnie z 9,96 do 14,03 p.p., a LIME z 13,49 do 19,08. Ranking losowy daje 7,99 p.p. comp. i 31,47 p.p. suff. LIME oraz IG prowadzą w swoich metrykach we wszystkich dziewięciu zestawieniach seedów przy maskowaniu.

## 34. Transformery EN/PL: porównanie wierności

**Jak czytać tabelę:** Pokazujemy metodę o najwyższej średniej comp. i metodę o najniższej średniej suff. przy usuwaniu 20% słów. Każdy wiersz korzysta z własnej próby 250 wejść. Pokazujemy trening 42 i seed metod losowych 101.

**Wniosek:** LIME prowadzi w comp. we wszystkich czterech wierszach. W SST-2 SHAP przejmuje prowadzenie w dwóch z dziewięciu zestawień seedów. Lider suff. zmienia się pomiędzy zbiorami. Różnice między wierszami obejmują język, zadanie, domenę i model.

## 35. Transformery: czy perturbacja zmienia ocenę metod?

**Jak czytać tabelę:** Na tych samych wejściach i rankingach odejmujemy wynik usuwania od wyniku maskowania. Dla comp. ujemna zmiana oznacza mniejszy spadek prawdopodobieństwa po zabraniu wskazanych słów. Dla suff. ujemna zmiana oznacza lepsze zachowanie wyniku pierwotnej klasy po pozostawieniu wskazanych słów. Pokazujemy opisowe różnice średnich dla treningu 42 i LIME 101. Odejmowanie wykonano przed zaokrągleniem.

**Wniosek:** Comp. LIME maleje we wszystkich zbiorach, a suff. zmienia się w obu kierunkach. W PolEmo2 przy 20% okluzja wyprzedza LIME w comp. po przejściu na maskowanie.

## 36. SNLI / BiLSTM B: porównanie na walidacji

**Główna myśl:** Na tej próbie przy 20% IG przewyższa random, ale LIME, SHAP i okluzja/usuwanie mają korzystniejsze średnie od IG.

**Jak czytać wykres:** To BiLSTM B/fastText z seedem 42 i tylko sześć zaakceptowanych par walidacyjnych. Lewy panel premiuje większy spadek po usunięciu słów, prawy mniejszy spadek po pozostawieniu tylko nich. Wszystkie linie korzystają z tych samych par; nie porównujemy różnych zestawów przykładów. Nie ma tu populacyjnych przedziałów ufności.

Krzywe nie muszą być monotoniczne: model może reagować inaczej na różne kombinacje słów. Dla krótkich par różne progi procentowe mogą wybrać tę samą liczbę słów, więc płaski odcinek nie musi oznaczać błędu.

**Co widać:** Przy 20% comp. wynosi 46,73 p.p. dla IG i 11,32 dla random. Suff. IG wynosi 17,81 p.p., a random 29,21. IG ma więc korzystniejsze średnie obu miar niż losowe wskazania. LIME, SHAP i okluzja/usuwanie osiągają jednak comp. około 60 p.p. oraz ujemną suff. (odpowiednio -17,70, -21,07 i -14,97 p.p.). W tym progu pozostawione przez nie fragmenty zwiększają średnie prawdopodobieństwo pierwotnej klasy względem pełnego wejścia.

**Wniosek:** Numerycznie zaakceptowane IG nie jest automatycznie najwierniejszą metodą. Na tych sześciu parach inne rankingi dają korzystniejsze średnie obu metryk przy 20%. To konkretny wynik diagnostyczny, nie ogólna ocena całego SNLI.

**Ważne rozróżnienie legendy:** Okluzja/usuwanie i okluzja/maskowanie oznaczają dwie metody tworzenia rankingu. Na tym wykresie obie oceniamy przez usuwanie słów. Tryb budowy wyjaśnienia i interwencja ewaluacyjna są oddzielnymi ustawieniami.

**Jak rozumieć ujemną sufficiency:** Definicja to `suff(k) = p_c(x) - p_c(R_k)`, gdzie `R_k` zawiera tylko wskazane słowa, a `c` jest klasą przewidzianą dla pełnego wejścia. Wartość ujemna oznacza więc `p_c(R_k) > p_c(x)`: po pozostawieniu fragmentu model przypisał średnio wyższe prawdopodobieństwo tej samej klasie niż przed interwencją. Na tym slajdzie dotyczy to przy 20% okluzji/usuwanie (-14,97 p.p.), LIME (-17,70 p.p.) i SHAP (-21,07 p.p.). Nie jest to ujemne prawdopodobieństwo.

**Granica wniosku z ujemnej wartości:** Pominięte słowa mogły osłabiać wynik klasy, ale skrócona para zdań jest też nowym, potencjalnie nienaturalnym wejściem dla modelu. Dlatego ujemna sufficiency jest obserwacją o reakcji modelu na tę konkretną interwencję, a nie dowodem, że pozostawione słowa są semantycznie wystarczające ani że metoda jest ogólnie najlepsza.

**Uwaga do interpretacji:** Mała celowo dobrana próba, jeden checkpoint i seed metod 101 ograniczają zakres wniosku.

## 37. CDSC-E / BiLSTM B: porównanie na walidacji

**Główna myśl:** Na CDSC-E największy spadek po usunięciu i najmniejszy po pozostawieniu słów osiągają przy 20% różne metody.

**Jak czytać wykres:** Używamy B/fastText z seedem 42, usuwania słów oraz sześciu wspólnych zaakceptowanych par walidacyjnych. Procedura jest taka sama jak w SNLI, ale dane i wyuczony model są inne. Oś Y opisuje różnicę prawdopodobieństwa w p.p., a nie jakość klasyfikacji z wcześniejszych tabel.

**Co widać:** Przy 20% najwyższe comp. ma LIME: 76,33 p.p.; dalej okluzja/usuwanie 72,46, SHAP 64,99 i IG 59,72. Najniższą suff. ma natomiast SHAP: -2,45 p.p., podczas gdy LIME ma 6,29, a IG 10,57. Random daje comp. 26,11 i suff. 27,46. IG przewyższa więc losowy ranking w obu średnich, ale nie prowadzi w żadnej z nich w tym progu.

**Wniosek:** Nie ma tu jednej metody, która przy 20% prowadzi w obu metrykach. LIME wskazuje fragmenty powodujące największy średni spadek po usunięciu, a fragmenty SHAP najlepiej podtrzymują prawdopodobieństwo po pozostawieniu. Ocena zależy od tego, który aspekt wierności porównujemy. Nie łączymy obu miar w arbitralny wynik zbiorczy.

**Uwaga do interpretacji:** Obserwacja dotyczy sześciu par, nie reprezentatywnego testu CDSC-E. Nie wnioskujemy o samym efekcie języka z różnic względem SNLI. Dwa warianty okluzji w legendzie opisują sposób tworzenia rankingu; ewaluacja całego wykresu pozostaje delete.

## 38. BiLSTM B/fastText: ocena zależy od perturbacji

**Główna myśl:** Sposób zmiany tekstu podczas oceny może odwrócić wskazanie lepszej metody, mimo zachowania tych samych rankingów słów.

Na tym slajdzie model to BiLSTM w wariancie B, który osobno koduje przesłankę i hipotezę, z embeddingami fastText i seedem treningu 42. Osobno pokazujemy SNLI i CDSC-E, po sześć wspólnych par walidacyjnych na zbiór. Porównujemy dwie metody: Integrated Gradients (IG) oraz okluzję przez usuwanie słów. Okluzja przypisuje ważność na podstawie zmiany wyniku po usunięciu pojedynczego słowa. IG przypisuje wkłady przez całkowanie gradientów od punktu odniesienia do wejścia.

Każda komórka z deltą to wynik metryki dla rankingu Integrated Gradients minus wynik tej samej metryki dla rankingu okluzji. Nie odejmujemy samych atrybucji. Comprehensiveness (comp.) mierzy spadek prawdopodobieństwa przewidzianej klasy po zaburzeniu 20% najwyżej ocenionych słów; większa wartość jest korzystniejsza. Sufficiency (suff.) mierzy spadek po pozostawieniu tylko tych słów, czyli zaburzeniu pozostałych; mniejsza wartość jest korzystniejsza. Dlatego dodatnia delta comp. sprzyja IG, a ujemna delta suff. sprzyja IG.

W CDSC-E delta comp. wynosi -12,75 p.p. przy usuwaniu: IG wypada gorzej od okluzji. Przy maskowaniu delta wynosi +3,21 p.p., więc IG wypada lepiej. Zmienił się znak różnicy i wskazanie lepszej metody według tej metryki. W SNLI delta comp. pozostaje ujemna dla obu sposobów oceny, choć zbliża się do zera po maskowaniu. Nie twierdzimy więc, że odwrócenie zachodzi zawsze.

**Uwaga do interpretacji:** Trzeba rozdzielić tworzenie rankingu od jego oceny. W tej tabeli okluzja zawsze tworzy ranking przez usuwanie pojedynczych słów. Następnie oba ustalone rankingi oceniamy raz przez usuwanie, raz przez maskowanie. Nie uruchamiamy okluzji z maskowaniem jako nowej metody wyjaśnienia. To ilustracja na małej próbie, a nie ranking populacyjny.

## 39. Przykład EN: te same słowa, różne atrybucje

**Główna myśl:** Krótki przykład EN ułatwia odczyt map.

Przesłanka brzmi „Trucks racing”, hipoteza „There are vehicles.”. Pokazujemy cztery metody na tym samym wejściu i dla tej samej pierwotnie przewidzianej klasy. Czerwony oznacza wkład dodatni, niebieski ujemny. Natężenie przeskalowano osobno dla każdej metody wyłącznie do wizualizacji.

**Uwaga do interpretacji:** Przykład to najkrótsze wejście rangi 0 w zaplanowanej kohorcie walidacyjnej; nie wybieraliśmy go po atrakcyjności wyjaśnienia lub poprawności predykcji.

## 40. Przykład PL: wyjaśnienie pary zdań

**Główna myśl:** Polska para ujawnia także wkład interpunkcji.

Przesłanka: „Mężczyzna biegnie .”. Hipoteza: „Mężczyzna w sportowych spodenkach biegnie po bieżni .”. Model przewiduje neutral, więc wyjaśniamy właśnie tę klasę. Zwracamy uwagę na różnice znaków i rozłożenia atrybucji, także przy kropkach. Nie usuwamy interpunkcji tylko dlatego, że nie pasuje do intuicji.

**Uwaga do interpretacji:** To wyjaśnienie decyzji modelu, nie uzasadnienie etykiety wzorcowej. Różne skale metod wykluczają porównanie surowego wkładu po samym kolorze.

## 41. XAI Transformerów: jak wypada każda metoda?

**Jak czytać tabelę.** Każdy zbiór daje dwa ustawienia oceny, usuwanie i maskowanie. To osiem ustawień, każde z własną średnią na tych samych 250 wejściach danego zbioru. We wszystkich bierzemy 20% najwyżej ocenionych słów. W comp. korzystniejszy jest większy spadek prawdopodobieństwa po usunięciu lub zamaskowaniu wskazanych słów. W suff. korzystniejszy jest mniejszy spadek, kiedy zachowujemy wskazane słowa. Pierwsze dwie kolumny liczą ustawienia, w których średnia metody jest korzystniejsza od losowego rankingu. Ostatnie dwie liczą najwyższe comp. i najniższe suff. wśród wszystkich porównywanych metod.

**LIME i SHAP.** LIME prowadzi w comp. przy usuwaniu na wszystkich czterech zbiorach i przy maskowaniu na trzech. SHAP najczęściej prowadzi w suff. Ma najniższą średnią na PolEmo2 przy obu sposobach oceny, na SNLI przy usuwaniu oraz na SST-2 przy maskowaniu. LIME ma najniższe suff. na SST-2 przy usuwaniu i na SNLI przy maskowaniu. W tym ostatnim przypadku średnie LIME i SHAP są blisko siebie, 7,43 i 7,53 p.p.

**IG i okluzja.** Obie metody wypadają lepiej od rankingu losowego w każdej metryce i każdym z ośmiu ustawień. IG ma najniższe suff. na CDSC-E przy usuwaniu i maskowaniu. Okluzja osiąga najwyższe comp. przy maskowaniu na PolEmo2, 42,67 p.p. wobec 41,44 p.p. dla LIME. Okluzja wybiera słowa na podstawie reakcji modelu na zakłócenie, a usuwanie i maskowanie w tabeli określają sposób późniejszej oceny rankingu.

**Attention rollout i gradient × wejście.** Rollout ma korzystniejsze średnie od losowych w sześciu ustawieniach dla każdej metryki. W obu ustawieniach CDSC-E jego średnie są gorsze od losowych. Gradient × wejście wyprzedza losowy ranking w comp. tylko na SST-2, przy obu sposobach oceny. W suff. wypada lepiej w pięciu ustawieniach, więc słabsze wyniki w comp. nie przenoszą się automatycznie na drugą metrykę.

**Granice wniosku.** To opis kolejności średnich przy treningu 42, seedzie metod losowych 101 i progu 20%. Jedno pierwsze miejsce może oznaczać różnicę 0,10 p.p. albo dużo większą. Licznik traktuje obie sytuacje tak samo. Zbiory mają osobne próby, a dwa sposoby oceny w danym zbiorze korzystają z tych samych przykładów. Tabela nie jest testem istotności ani wynikiem uśrednionym po seedach.

## 42. XAI BiLSTM B: liderzy zmieniają się po maskowaniu

**Jak czytać tabelę.** Każdy wiersz wskazuje najwyższe comp. i najniższe suff. wśród metod na sześciu wspólnych parach walidacyjnych danego zbioru. Używamy B/fastText, treningu 42, seeda metod losowych 101 i progu 20%. Ujemne suff. oznacza, że po pozostawieniu wskazanych słów średnie prawdopodobieństwo pierwotnej klasy rośnie.

**SNLI.** LIME ma najwyższe comp. zarówno przy usuwaniu (60,94 p.p.), jak i przy maskowaniu (64,22 p.p.). W suff. lider zmienia się z SHAP przy usuwaniu na okluzję z maską przy maskowaniu. Przy maskowaniu różnica między okluzją z maską a SHAP wynosi ok. 0,67 p.p.

**CDSC-E.** Przy usuwaniu LIME ma najwyższe comp. (76,33 p.p.), a SHAP najniższe suff. (-2,45 p.p.). Przy maskowaniu pierwsze miejsce w comp. przejmuje okluzja z maską (38,88 p.p.), a w suff. LIME (-5,57 p.p.), blisko SHAP (-5,46 p.p.). „Okluzja z maską” opisuje budowę rankingu. „Ocena przez maskowanie” oznacza, że do sprawdzenia dowolnego gotowego rankingu zastępujemy słowa maską.

**Co z pozostałymi metodami?** Na pokazanych próbach BiLSTM B IG, gradient × wejście oraz oba warianty okluzji mają wyższe comp. i niższe suff. od rankingu losowego we wszystkich czterech ustawieniach. Tak samo wypadają LIME i SHAP. Przykładowo IG na CDSC-E przy usuwaniu osiąga 59,72 p.p. comp. i 10,57 p.p. suff. wobec 26,11 i 27,46 p.p. dla losowego rankingu. Attention rollout korzysta z warstw uwagi Transformera, dlatego nie występuje w tej tabeli.

**Wniosek wspólny.** Przy usuwaniu w tym ustawieniu LIME osiąga najwyższe comp. we wszystkich czterech testach Transformerów i obu próbach BiLSTM B. Wynik odpowiada na pytanie o usunięcie słów. Gdy pytamy, czy wskazane słowa same wystarczą do podtrzymania wyniku, kolejność metod się zmienia. Porównanie obu metryk i obu sposobów zmiany tekstu daje pełniejszy obraz niż wskazanie jednego zwycięzcy. Wyniki BiLSTM B opisują małe, celowo dobrane próby walidacyjne, więc nie porównujemy ich bezpośrednio z wynikami testowymi Transformerów.

## 43. Aplikacja: co nowego jest dostępne?

**Główna myśl:** W aplikacji można już rzeczywiście wyjaśniać własne wejścia i porównywać metody XAI.

Na poprzednim spotkaniu aplikacja udostępniała modele bazowe EN/PL i wyjaśnienia TF-IDF. Teraz Eksplorator udostępnia także 12 dostrojonych Transformerów (po trzy seedy na zbiór) oraz cztery checkpointy BiLSTM z fastText i seedem 42. Dla SNLI i CDSC-E można wybrać A, gdzie para jest jednym ciągiem, lub B, gdzie model koduje przesłankę i hipotezę osobno.

Dla Transformerów działają IG, gradient × wejście, okluzja, losowe ważności, LIME, SHAP i attention rollout. To rzeczywiste obliczenia lokalnego modelu. Kolory rozróżniają atrybucje ze znakiem, rozkład uwagi i losowy punkt odniesienia; nie przedstawiamy ich jako jednakowej skali. Aplikacja pokazuje również ograniczenie długości wejścia i pochodzenie modelu. Wagi muszą być dostępne lokalnie, a LIME i SHAP mogą wymagać dłuższego oczekiwania.

Strona „Porównanie metod” liczy wyjaśnienia dla tych samych wag modelu, tego samego wejścia i tej samej pierwotnie przewidzianej klasy. Dla NLI pokazuje osobno przesłankę i hipotezę. Comp./suff. dla tego przykładu można policzyć przez usuwanie lub maskowanie słów, przy progach 1, 5, 10, 20 i 50%. Zakładka „Wierność” pokazuje zapisane krzywe testowe dla Transformerów na czterech zbiorach. „Wyniki modeli” obejmują metryki 57 treningów końcowych i wykresy, w tym porównanie A i B.

Ustawienia interaktywne są jawne: IG 50 kroków, LIME 500 perturbacji, SHAP budżet 2049 ocen i seed metod losowych 101. To konfiguracja do pojedynczego zapytania, odrębna od adaptacyjnej diagnostyki Gaussa dla BiLSTM B opisanej wcześniej. Dostępność aplikacji nie oznacza uruchamiania pełnej kampanii badawczej przy każdym kliknięciu.

**Jeśli pokazujemy krótkie demo:** Wybieramy CDSC-E i BiLSTM B, wskazujemy wariant A na liście modeli, a następnie porównujemy kilka szybkich metod na jednej parze zdań. Pokazujemy wynik comp./suff. po usuwaniu i maskowaniu. Na koniec otwieramy „Wierność”, aby pokazać zapisane krzywe testowe Transformera dla CDSC-E.

**Uwaga do zakresu:** Eksplorator liczy predykcję i atrybucje na żywo dla jednego wejścia. „Wierność” wczytuje wyniki zbiorcze z wcześniejszej ewaluacji. Do korzystania z Eksploratora potrzebne są lokalne wagi wybranego modelu.

## 44. Ograniczenia interpretacji

**Główna myśl:** Omawiamy ograniczenia badania, a nie status pobierania wyników.

Próba diagnostyczna BiLSTM B pozostaje mała i celowo dobrana. Braki IG oraz różne zakresy prób ograniczają porównania. Dla EN/PL zmienia się również domena i pretraining. Bootstrap po wejściach nie zastępuje zmienności treningu, a sama masa hipotezy nie dowodzi ignorowania przesłanki.

**Uwaga do interpretacji:** Pełne wyniki czterech zbiorów nie usuwają ograniczeń planu badawczego.

## 45. Wnioski i następny krok

**Główna myśl:** Podsumowujemy potwierdzone wyniki i wyznaczamy dalsze analizy.

W NLI wariant A podaje całą parę zdań do jednego BiLSTM, a B osobno koduje przesłankę i hipotezę, po czym porównuje ich wektory w głowicy. Dlatego zdanie o przewadze B oznacza przewagę tego drugiego sposobu reprezentacji pary w zbadanych konfiguracjach, nie uniwersalną przewagę każdej architektury oznaczonej literą B. Zachowujemy też wnioski o Transformerach, kontroli IG i wrażliwości na perturbację. Przy usuwaniu 20% słów LIME ma najwyższe comp. w czterech zbiorach na pokazanych checkpointach. Najniższe suff. zależy od zbioru. Dalsze prace dotyczą użycia przesłanki, e-SNLI, ablacji i odpowiedzi na pytania badawcze w raporcie.

## Doprecyzowania zakresu i ograniczeń

Kontrole zgodności z Captum i adaptacyjnej zbieżności na slajdach 19-21 dotyczą BiLSTM B. IG Transformerów na slajdach 23-32 i 38 obliczono z 50 krokami, bez kontroli zbieżności na tych wejściach. Odczytujemy jego metryki jako wyniki tego przybliżenia, a nie potwierdzony ranking dokładnych atrybucji. Dotyczy to zwłaszcza najniższego suff. IG na CDSC-E. Nie przenosimy akceptacji 81/90 z BiLSTM na Transformery.

W SST-2 grupowanie identycznych tekstów nie zapewnia rozdzielenia wszystkich fraz tego samego zdania źródłowego między trening i walidację. Mówimy o ograniczeniu podziału i strojenia, bez twierdzenia o wykazanym przenikaniu danych do lokalnego testu.

Na slajdach 13 i 42 przewaga BiLSTM B dotyczy całych zbadanych konfiguracji: modele mają różne głowice i osobno wybrane hiperparametry. Wynik nie izoluje wpływu samego osobnego kodowania zdań. LIME używa ważonej regresji Ridge bez selekcji cech, więc daje pełny ranking. Zupełność IG może dotyczyć zarówno logitu, jak i prawdopodobieństwa; jednostka błędu zależy od wyjaśnianej funkcji.
