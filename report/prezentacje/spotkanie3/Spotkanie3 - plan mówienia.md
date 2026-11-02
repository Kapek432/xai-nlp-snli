# Spotkanie 3 - plan mówienia

Notatki odpowiadają 35 slajdom prezentacji AGH 16:9. Osiem slajdów to jawne placeholdery na XAI PolEmo2, SNLI i CDSC-E oraz wspólne porównania. Docelowo uzupełniamy je przed wystąpieniem; obecna wersja nie deklaruje dostępności brakujących wyników.

## Przed prezentacją

- Uzupełnić wszystkie slajdy oznaczone `placeholder` w źródle TeX, a następnie ich notatki i końcową syntezę.
- Sprawdzić wspólne wejścia, seedy, wielkości prób i niepewność; zachować polskie opisy wykresów.
- Usunąć oznaczenia placeholderów dopiero po wstawieniu sprawdzonych wyników. Następnie otworzyć aktualny raport i prezentację.

## 1. Tytuł

**Główna myśl:** Przejście od fundamentu do pomiarów.

Przypominamy temat projektu i autorów. W poprzedniej prezentacji przedstawialiśmy dane, literaturę i modele bazowe; teraz pokazujemy wytrenowane modele oraz rzeczywiste wyniki metod XAI. Materiał pozostaje prezentacją postępu, ponieważ trzy oceny XAI Transformerów są jeszcze otwarte.

**Uwaga do interpretacji:** Zapowiadamy rozdzielenie jakości modelu, poprawności obliczeń i wierności wyjaśnienia.

## 2. Plan prezentacji

**Główna myśl:** Pięć części wystąpienia.

Najpierw krótko przypominamy cel i stan prac. Następnie omawiamy jakość modeli, wspólny protokół metod XAI, kontrolę numeryczną IG i wyniki porównania. Na końcu wskazujemy ograniczenia i zadania do domknięcia.

**Uwaga do interpretacji:** Nie powtarzamy całego przeglądu literatury z poprzedniego spotkania.

## 3. Od jakości predykcji do wierności wyjaśnień

**Główna myśl:** Pytania badawcze pozostają te same.

RQ1 dotyczy wierności, RQ2 poprawności implementacji, RQ3 zależności od hipotezy, a RQ4 powtarzalności obserwacji w zadaniach PL. Dzisiejsze dane dają częściowe odpowiedzi, przede wszystkim dla RQ2 i porównania metod. Nie mamy jeszcze kompletnej odpowiedzi na pytanie o ignorowanie przesłanki.

**Uwaga do interpretacji:** Wierność oznacza związek wyjaśnienia z zachowaniem modelu; nie jest tym samym co intuicyjna poprawność uzasadnienia.

## 4. Zakres spotkania 3

**Główna myśl:** Zakres prezentacji obejmuje modele, kontrole i XAI wszystkich czterech zbiorów.

Podane liczby to powtórzenia określonych wariantów, nie liczba rodzajów sieci. BiLSTM: 3 warianty SST-2 + 6 SNLI + 2 PolEmo2 + 4 CDSC-E = 15 wariantów; każdy dla seedów 42, 43, 44, czyli 45 treningów końcowych. Transformery: po jednym dostrajanym modelu na każdy z 4 zbiorów i po 3 seedy, czyli 12 treningów. Szczegółowe rozpisanie pokazujemy na slajdach „Skąd 15 wariantów BiLSTM?” i „Skąd 12 treningów Transformerów?”.

Przedstawiamy dwa tory: jakość wytrenowanych modeli oraz ocenę ich wyjaśnień. Docelowo omawiamy SST-2, PolEmo2, SNLI i CDSC-E. W tej wersji roboczej osiem slajdów ma oznaczone miejsca na brakujące wyniki. Przed wystąpieniem uzupełniamy je po weryfikacji źródeł.

**Uwaga do interpretacji:** Zakres docelowego wystąpienia nie jest deklaracją, że wyniki są już dziś zaimportowane.

## 5. Dane i zakres wnioskowania

**Główna myśl:** Zakres próby określa zakres wniosku.

Jakość klasyfikacji mierzymy na testach. SST-2 ma 872 przykłady, bo rolę testu pełni publiczna walidacja GLUE. Wspólna próba porównania metod XAI zawiera 250 wejść. Diagnostyka BiLSTM B korzysta z sześciu celowo dobranych przykładów walidacyjnych na model i nie jest drugim testem jakości całego systemu.

**Uwaga do interpretacji:** Nie łączymy wyników z testu i małej próby walidacyjnej w jedną średnią.

## 6. BiLSTM: reprezentacja tekstu i pary NLI

**Główna myśl:** Co faktycznie zmienia wariant B?

W A para jest jednym ciągiem i BiLSTM buduje wspólną reprezentację. W B ten sam enkoder osobno tworzy wektor przesłanki u i wektor hipotezy v. Głowica to końcowy klasyfikator, który przelicza otrzymane cechy na wyniki trzech klas NLI. Dostaje cztery bloki cech, bo ma oceniać relację między zdaniami, a nie wyłącznie treść każdego z nich.

- **u oraz v:** zachowują informacje o obu zdaniach. Ich kolejność pozwala rozróżnić przesłankę i hipotezę, co jest ważne, bo wynikanie nie jest relacją symetryczną.
- **|u - v|:** dla każdego wymiaru mówi, jak duża jest różnica między odpowiadającymi cechami obu zdań. Wartość bezwzględna zachowuje wielkość różnicy, a usuwa jej znak. Ten blok jest symetryczny, ale całe wejście głowicy nadal zachowuje role zdań dzięki osobnym u i v.
- **u ⊙ v:** mnoży odpowiadające cechy obu wektorów. Daje bezpośrednie interakcje między reprezentacjami: wartość iloczynu zależy od obu zdań jednocześnie. Nie jest to mnożenie słów ani dopasowanie słowo do słowa.

Dlaczego liczymy te dodatkowe bloki przed głowicą? W naszej implementacji głowica jest warstwą liniową. Gdyby dostała tylko sklejenie [u; v], wynik każdej klasy byłby sumą ważonych cech przesłanki i hipotezy. Nie miałaby jawnych iloczynów cech ani ich bezwzględnych różnic. Dodanie tych bloków udostępnia jej nieliniowe cechy porównania, mimo że sama końcowa warstwa pozostaje liniowa. Enkoder i wagi głowicy uczą się, które cechy są użyteczne do rozróżniania klas.

To wybór konstrukcji modelu, nie matematyczny wymóg dla każdego NLI. Wymiary u i v są wyuczonymi cechami, a nie gotowymi nazwanymi pojęciami. Mała różnica lub duży iloczyn same w sobie nie oznaczają wynikania ani sprzeczności. Sprawdzamy przydatność całego wariantu empirycznie.

Porównujemy inicjalizacje scratch, GloVe i fastText. Hiperparametry A i B wybieramy osobno w takim samym budżecie. Obserwowana różnica wyników dotyczy więc całego wariantu modelu, a nie dowodzi samodzielnej korzyści z jednego bloku cech.

**Uwaga do interpretacji:** Nie nazywamy B dowodem poprawnego rozumowania; lepszy wynik klasyfikacji nie wyklucza artefaktów.

## 7. Skąd 15 wariantów BiLSTM?

**Główna myśl:** Piętnaście to suma kombinacji zbioru, kodowania i embeddingów.

Dla SST-2 mamy jeden tekst i trzy inicjalizacje embeddingów: scratch, GloVe, fastText, więc 3 warianty. Dla SNLI mamy dwa sposoby kodowania pary, A i B, oraz te same trzy embeddingi: 2 × 3 = 6. PolEmo2 ma jeden tekst i dwa embeddingi, scratch oraz fastText: 2 warianty. CDSC-E ma A i B oraz dwa embeddingi: 2 × 2 = 4. Suma wynosi 3 + 6 + 2 + 4 = 15. GloVe wykorzystujemy tylko dla EN, dlatego PL nie ma trzeciej inicjalizacji.

Każdy z tych 15 wariantów powtarzamy z trzema seedami treningu: 42, 43 i 44. Otrzymujemy 15 × 3 = 45 treningów końcowych. Trzy seedy to trzy powtórzenia tej samej konfiguracji; nie tworzą trzech nowych architektur. Scratch oznacza embeddingi uczone od zera, GloVe i fastText określają źródło inicjalizacji.

**Uwaga do interpretacji:** Wariant to nie pojedynczy trening i nie pojedynczy zestaw hiperparametrów z siatki strojenia. Każdy wariant najpierw przechodzi osobny dobór ustawień.

## 8. Skąd 12 treningów Transformerów?

**Główna myśl:** Cztery zadania ze zbiorami razy trzy seedy dają dwanaście dostrojonych modeli.

Dostrajanie wykonujemy osobno dla każdego zbioru: DistilBERT dla SST-2, DistilBERT dla SNLI, HerBERT dla PolEmo2 i HerBERT dla CDSC-E. To cztery niezależne konfiguracje zadania i modelu, mimo że są tylko dwie nazwy bazowych architektur. Po doborze ustawień każdą konfigurację trenujemy z seedami 42, 43 i 44: 4 × 3 = 12 treningów końcowych.

Seed ustawia generator losowy, który wpływa m.in. na inicjalizację uczonych parametrów oraz tasowanie przykładów. Trzy powtórzenia pozwalają pokazać, czy wynik jest podobny przy innej losowości treningu. Nie są to trzy podziały cross-validation: zbiory treningowe, walidacyjne i testowe pozostają ustalone.

**Uwaga do interpretacji:** Dwa modele bazowe nie oznaczają dwóch wspólnych klasyfikatorów dla wszystkich zbiorów. Każdy zbiór ma własne dostrojone wagi.

## 9. Strojenie a treningi końcowe

**Główna myśl:** Próby strojenia wybierają ustawienia, a treningi końcowe mierzą wynik po tym wyborze.

Dla każdego wariantu BiLSTM sprawdzamy siatkę: hidden size 128/256, learning rate 0,001/0,0005, dropout 0,2/0,5 oraz batch size 32/64. Cztery niezależne osie po dwie wartości dają 2 × 2 × 2 × 2 = 16 prób. Przy 15 wariantach to 240 prób strojenia. Dla Transformerów sprawdzamy dwa tempa uczenia (0,00002/0,00005), dwa weight decay (0/0,01) oraz dwa limity długości wejścia zależne od zbioru. To 2 × 2 × 2 = 8 prób na zbiór, czyli 32 dla czterech zbiorów.

Wybieramy ustawienia według wyniku walidacyjnego: accuracy w EN i macro-F1 w PL. Nie wybieramy ich na teście. Następnie trenujemy wybraną konfigurację dla seedów 42, 43 i 44. Dlatego 45 treningów BiLSTM i 12 Transformerów nie obejmuje strojenia: to 57 końcowych modeli. Osobno mamy 240 + 32 = 272 próby doboru ustawień. Łącznie etap obejmuje 329 uruchomień treningowych, a zadania XAI są liczone jeszcze oddzielnie.

W tabelach wyników podajemy średnią i próbne odchylenie standardowe z trzech treningów końcowych, nie najlepszy seed. SD z treningów nie jest przedziałem ufności po przykładach.

**Uwaga do interpretacji:** Jedna próba strojenia lub trening końcowy może obejmować wiele epok. Liczby 16, 8, 45 i 12 nie są liczbami epok ani zadań XAI.

## 10. BiLSTM: wyniki testowe EN

**Główna myśl:** W EN korzyść z B jest wyraźna w badanych wariantach.

Dla SST-2 wyniki embeddingów są dość bliskie; fastText i scratch osiągają około 84% macro-F1. W SNLI najlepszy średni wynik zbadanych BiLSTM ma B/GloVe: 74,66%. Wszystkie warianty B przewyższają odpowiadające im A. Liczba parametrów uwzględnia embeddingi i może się różnić po doborze rozmiaru modelu.

**Uwaga do interpretacji:** Nie wybieramy modelu po wyniku testu; tabela opisuje zaplanowane konfiguracje i ich końcowe pomiary.

## 11. BiLSTM: wyniki testowe PL

**Główna myśl:** Pretraining nie daje jednolitej przewagi.

Na PolEmo2 fastText poprawia średnie macro-F1 względem scratch. Na CDSC-E sytuacja jest odwrotna dla B: scratch ma 84,46%, a fastText 79,17%. To pokazuje, dlaczego potrzebne jest zestawienie wariantów zamiast założenia, że embedding pretrenowany zawsze pomaga.

**Uwaga do interpretacji:** Nie przypisujemy tej różnicy samemu językowi polskiemu ani nie twierdzimy, że scratch jest ogólnie lepszy.

## 12. NLI: różnica B minus A

**Główna myśl:** Różnice liczymy po tych samych seedach.

Od wyniku B odejmujemy wynik A osobno dla seedów 42, 43 i 44, a dopiero potem obliczamy średnią i SD. Wszystkie pięć średnich różnic jest dodatnich. W SNLI to około 6-9 p.p., a w CDSC-E około 26 p.p. Pozostaje to porównaniem całych wariantów po strojeniach.

**Uwaga do interpretacji:** Nie odejmujemy odchyleń standardowych i nie ogłaszamy istotności statystycznej na podstawie samych średnich.

## 13. Transformery: wyniki testowe EN/PL

**Główna myśl:** Wszystkie modele transformerowe są już wytrenowane.

DistilBERT wykorzystujemy dla EN, HerBERT dla PL. W każdym zadaniu ich średnie macro-F1 przewyższa wszystkie badane warianty BiLSTM. Na CDSC-E trzeba patrzeć również na macro-F1, ponieważ accuracy zawyża wrażenie jakości przy dominującej klasie neutralnej.

**Uwaga do interpretacji:** Wyższa jakość predykcji nie oznacza automatycznie bardziej wiernych wyjaśnień.

## 14. Wspólny kontrakt porównania metod

**Główna myśl:** Porównanie wymaga stałego celu i wspólnych słów.

Wyjaśniamy klasę przewidzianą na oryginalnym wejściu i zachowujemy ją podczas perturbacji. Uzgadniamy pozycje słów, aby każda metoda wybierała z tej samej przestrzeni cech. W NLI obejmuje to oba zdania. SHAP działa w zaimplementowanym wariancie PermutationExplainer, a nie wcześniej planowanym Partition.

**Uwaga do interpretacji:** Nie porównujemy bezpośrednio surowych wielkości atrybucji logitowych i probabilistycznych. Attention rollout nie jest gwarantowanym wyjaśnieniem przyczynowym.

## 15. IG: co sprawdzamy przed interpretacją?

**Główna myśl:** Kontrola numeryczna poprzedza interpretację.

Zupełność sprawdza, czy suma atrybucji odtwarza różnicę logitu między wejściem a punktem odniesienia. Własne IG i Captum są bardzo bliskie dla identycznego schematu 256 punktów Gaussa. Osobno kontrolujemy zbieżność przy coraz większej liczbie punktów. Akceptacja wymaga także stabilizacji atrybucji między rozdzielczościami; najwcześniej następuje przy 1024 punktach.

**Uwaga do interpretacji:** Błąd zupełności ma jednostkę logitu. Kontrola Captum nie obejmowała całej adaptacyjnej drabiny, a zupełność nie wystarcza do dowodu wierności rankingu.

## 16. BiLSTM B: dostępność zaakceptowanych IG

**Główna myśl:** Braki IG są częścią wyniku.

Z 90 zaplanowanych przypadków zaakceptowano 81. Pięć nie przeszło kryteriów numerycznych, cztery przekroczyły limit 180 sekund. Dostępność jest nierówna między wariantami, szczególnie dla SNLI/scratch. Porównania ograniczamy do tych samych zaakceptowanych wejść dla wszystkich metod danego modelu.

**Uwaga do interpretacji:** Nie zastępujemy braków zerowymi atrybucjami. Wyniki po wykluczeniu przypadków są warunkowe i wykluczenia mogą być systematyczne.

## 17. Jak mierzymy wierność wyjaśnień?

**Główna myśl:** Dwie metryki odpowiadają na różne pytania.

Comprehensiveness: zabieramy wybrane słowa i pytamy, jak mocno spadło prawdopodobieństwo pierwotnej klasy. Sufficiency: zostawiamy wybrane słowa i pytamy, czy wystarczą do podtrzymania decyzji. Dla pierwszej metryki wyżej jest lepiej, dla drugiej niżej. Nie zmieniamy celu po perturbacji i nie obcinamy ujemnych wartości.

**Uwaga do interpretacji:** Delete usuwa słowa, a mask pozostawia znaczniki w ich miejscach. W modelu BiLSTM jest to <unk>, a nie specjalny token Transformerów.

## 18. SST-2: pełny odbiór XAI, wspólna próba

**Główna myśl:** Liczba ocen nie jest liczbą unikalnych tekstów.

39 zadań obejmuje różne metody i seedy. Metody szybsze mają pełne 872 wejścia, a kosztowniejsze 250. Dla uczciwego zestawienia sprowadzamy wszystkie do identycznych 250 tekstów. Na slajdach pokazujemy model 42 i metodę losową 101; pełne artefakty zachowują wszystkie seedy.

**Uwaga do interpretacji:** Pasma są punktowymi przedziałami bootstrap po wejściach, warunkowymi względem checkpointu i seeda metody; nie służą do twierdzenia o ogólnej istotności całych krzywych.

## 19. SST-2 / DistilBERT: usuwanie słów

**Główna myśl:** SST-2: ocena przez delete.

Najpierw czytamy osie i kierunki obu metryk. Przy 20% słów comp. LIME wynosi 63,68 p.p., SHAP 63,27, IG 51,40, a random 12,75. Suff. dla LIME i SHAP jest bliska 1 p.p. W tym ustawieniu wybrane przez nie fragmenty silnie wpływają na pierwotną klasę, a jednocześnie pozwalają ją podtrzymać. To odczyt dla konkretnego modelu, próby i progu.

**Uwaga do interpretacji:** Różnica LIME-SHAP jest mała; nie ogłaszamy zwycięzcy na podstawie samego położenia średnich lub nakładania pasm.

## 20. SST-2 / DistilBERT: maskowanie słów

**Główna myśl:** SST-2: ta sama ocena z maskowaniem.

Wejścia, atrybucje i seedy pozostają takie same, zmienia się sposób perturbacji. Przy 20% comp. LIME wynosi 56,44 p.p., SHAP 55,85, IG 49,53. Dla niektórych metod suff. jest lekko ujemna, czyli po pozostawieniu wybranych słów model może być nawet bardziej pewny pierwotnej klasy niż na pełnym tekście.

**Uwaga do interpretacji:** Ujemna sufficiency jest dopuszczalną różnicą prawdopodobieństw; nie jest ujemną pewnością modelu.

## 21. PolEmo2 / HerBERT: usuwanie słów

**Główna myśl:** PolEmo2: wierność wyjaśnień Transformerów, usuwanie słów.

**PLACEHOLDER - do uzupełnienia:** Wstawić parę wykresów comp./suff. z kompletnych, zweryfikowanych wyników. Korzystać z tych samych wejść dla wszystkich porównywanych metod. Podać liczebność wspólnej próby, checkpoint, seed treningu i seedy metod oraz opisać zakres przedziałów. Dodać dwa zdania odczytu krzywych, oparte na rzeczywistych wartościach.

**Uwaga do interpretacji:** Nie kopiujemy wyniku lub wniosku z SST-2. Przy zestawieniu delete/mask zachowujemy te same wyjaśnienia, wejścia i checkpoint.

## 22. PolEmo2 / HerBERT: maskowanie słów

**Główna myśl:** PolEmo2: wierność wyjaśnień Transformerów, maskowanie słów.

**PLACEHOLDER - do uzupełnienia:** Wstawić parę wykresów comp./suff. z kompletnych, zweryfikowanych wyników. Korzystać z tych samych wejść dla wszystkich porównywanych metod. Podać liczebność wspólnej próby, checkpoint, seed treningu i seedy metod oraz opisać zakres przedziałów. Dodać dwa zdania odczytu krzywych, oparte na rzeczywistych wartościach.

**Uwaga do interpretacji:** Nie kopiujemy wyniku lub wniosku z SST-2. Przy zestawieniu delete/mask zachowujemy te same wyjaśnienia, wejścia i checkpoint.

## 23. SNLI / DistilBERT: usuwanie słów

**Główna myśl:** SNLI: wierność wyjaśnień Transformerów, usuwanie słów.

**PLACEHOLDER - do uzupełnienia:** Wstawić parę wykresów comp./suff. z kompletnych, zweryfikowanych wyników. Korzystać z tych samych wejść dla wszystkich porównywanych metod. Podać liczebność wspólnej próby, checkpoint, seed treningu i seedy metod oraz opisać zakres przedziałów. Dodać dwa zdania odczytu krzywych, oparte na rzeczywistych wartościach.

**Uwaga do interpretacji:** Nie kopiujemy wyniku lub wniosku z SST-2. Przy zestawieniu delete/mask zachowujemy te same wyjaśnienia, wejścia i checkpoint.

## 24. SNLI / DistilBERT: maskowanie słów

**Główna myśl:** SNLI: wierność wyjaśnień Transformerów, maskowanie słów.

**PLACEHOLDER - do uzupełnienia:** Wstawić parę wykresów comp./suff. z kompletnych, zweryfikowanych wyników. Korzystać z tych samych wejść dla wszystkich porównywanych metod. Podać liczebność wspólnej próby, checkpoint, seed treningu i seedy metod oraz opisać zakres przedziałów. Dodać dwa zdania odczytu krzywych, oparte na rzeczywistych wartościach.

**Uwaga do interpretacji:** Nie kopiujemy wyniku lub wniosku z SST-2. Przy zestawieniu delete/mask zachowujemy te same wyjaśnienia, wejścia i checkpoint.

## 25. CDSC-E / HerBERT: usuwanie słów

**Główna myśl:** CDSC-E: wierność wyjaśnień Transformerów, usuwanie słów.

**PLACEHOLDER - do uzupełnienia:** Wstawić parę wykresów comp./suff. z kompletnych, zweryfikowanych wyników. Korzystać z tych samych wejść dla wszystkich porównywanych metod. Podać liczebność wspólnej próby, checkpoint, seed treningu i seedy metod oraz opisać zakres przedziałów. Dodać dwa zdania odczytu krzywych, oparte na rzeczywistych wartościach.

**Uwaga do interpretacji:** Nie kopiujemy wyniku lub wniosku z SST-2. Przy zestawieniu delete/mask zachowujemy te same wyjaśnienia, wejścia i checkpoint.

## 26. CDSC-E / HerBERT: maskowanie słów

**Główna myśl:** CDSC-E: wierność wyjaśnień Transformerów, maskowanie słów.

**PLACEHOLDER - do uzupełnienia:** Wstawić parę wykresów comp./suff. z kompletnych, zweryfikowanych wyników. Korzystać z tych samych wejść dla wszystkich porównywanych metod. Podać liczebność wspólnej próby, checkpoint, seed treningu i seedy metod oraz opisać zakres przedziałów. Dodać dwa zdania odczytu krzywych, oparte na rzeczywistych wartościach.

**Uwaga do interpretacji:** Nie kopiujemy wyniku lub wniosku z SST-2. Przy zestawieniu delete/mask zachowujemy te same wyjaśnienia, wejścia i checkpoint.

## 27. Transformery EN/PL: porównanie wierności

**Główna myśl:** Które obserwacje powtarzają się w EN/PL?

**PLACEHOLDER - do uzupełnienia:** Przygotować wspólne zestawienie z czterech zbiorów po imporcie i kontroli kompletności. Zachować rozdzielenie modeli, seedów, prób i progów. Wniosek sformułować dopiero po odczycie porównań; nie zakładać uniwersalnego zwycięzcy.

**Uwaga do interpretacji:** Porównania między zbiorami opisują różne zadania i domeny. Różnice językowe nie są izolowanym czynnikiem.

## 28. Transformery: czy perturbacja zmienia ocenę metod?

**Główna myśl:** Jak zmiana perturbacji wpływa na porównanie metod?

**PLACEHOLDER - do uzupełnienia:** Przygotować wspólne zestawienie z czterech zbiorów po imporcie i kontroli kompletności. Zachować rozdzielenie modeli, seedów, prób i progów. Wniosek sformułować dopiero po odczycie porównań; nie zakładać uniwersalnego zwycięzcy.

**Uwaga do interpretacji:** Porównania między zbiorami opisują różne zadania i domeny. Różnice językowe nie są izolowanym czynnikiem.

## 29. SNLI / BiLSTM B: porównanie na walidacji

**Główna myśl:** SNLI B to kontrola diagnostyczna, nie benchmark populacyjny.

Pokazujemy B/fastText z seedem 42 i sześć wspólnych zaakceptowanych wejść. Przy 20% delete różnica comp. IG minus random wynosi około +35,41 p.p., ale IG minus occlusion/delete około -13,12 p.p. To pokazuje użyteczność obu punktów odniesienia: losowego i perturbacyjnego.

**Uwaga do interpretacji:** Bez przedziałów populacyjnych, bez porównywania wielkości efektu z testowym SST-2 jako równoważnych oszacowań.

## 30. CDSC-E / BiLSTM B: porównanie na walidacji

**Główna myśl:** CDSC-E: ta sama procedura, inne dane.

W polskim NLI wykorzystujemy tę samą rodzinę modelu i ustawienia ilustracji, ponownie na sześciu wejściach. Przy 20% delete różnica comp. IG minus random wynosi około +33,60 p.p., a IG minus occlusion/delete -12,75 p.p. Podobieństwo wybranej obserwacji nie jest dowodem pełnej zgodności EN/PL.

**Uwaga do interpretacji:** Inny zbiór i inny checkpoint pozostają czynnikami zakłócającymi interpretację językową.

## 31. Wynik zależy od sposobu perturbacji

**Główna myśl:** Sposób oceny może zmienić znak kontrastu.

W tabeli odejmujemy wynik occlusion/delete od IG dla tych samych wejść. Dla comp. dodatni znak sprzyja IG, dla suff. ujemny. W CDSC-E comp. zmienia się z -12,75 p.p. przy delete na +3,21 przy mask. Nie zmieniliśmy wyjaśnień, tylko interwencję ewaluacyjną.

**Uwaga do interpretacji:** Nazwa occlusion/delete dotyczy tworzenia atrybucji, a kolumna perturbacja sposobu mierzenia ich wierności. To dwa różne ustawienia.

## 32. Przykład EN: te same słowa, różne atrybucje

**Główna myśl:** Krótki przykład EN ułatwia odczyt map.

Przesłanka brzmi „Trucks racing”, hipoteza „There are vehicles.”. Pokazujemy cztery metody na tym samym wejściu i dla tej samej pierwotnie przewidzianej klasy. Czerwony oznacza wkład dodatni, niebieski ujemny. Natężenie przeskalowano osobno dla każdej metody wyłącznie do wizualizacji.

**Uwaga do interpretacji:** Przykład to najkrótsze wejście rangi 0 w zaplanowanej kohorcie walidacyjnej; nie wybieraliśmy go po atrakcyjności wyjaśnienia lub poprawności predykcji.

## 33. Przykład PL: wyjaśnienie pary zdań

**Główna myśl:** Polska para ujawnia także wkład interpunkcji.

Przesłanka: „Mężczyzna biegnie .”. Hipoteza: „Mężczyzna w sportowych spodenkach biegnie po bieżni .”. Model przewiduje neutral, więc wyjaśniamy właśnie tę klasę. Zwracamy uwagę na różnice znaków i rozłożenia atrybucji, także przy kropkach. Nie usuwamy interpunkcji tylko dlatego, że nie pasuje do intuicji.

**Uwaga do interpretacji:** To wyjaśnienie decyzji modelu, nie uzasadnienie etykiety wzorcowej. Różne skale metod wykluczają porównanie surowego wkładu po samym kolorze.

## 34. Ograniczenia interpretacji

**Główna myśl:** Omawiamy ograniczenia badania, a nie status pobierania wyników.

Próba diagnostyczna BiLSTM B pozostaje mała i celowo dobrana. Braki IG oraz różne zakresy prób ograniczają porównania. Dla EN/PL zmienia się również domena i pretraining. Bootstrap po wejściach nie zastępuje zmienności treningu, a sama masa hipotezy nie dowodzi ignorowania przesłanki.

**Uwaga do interpretacji:** Pełne wyniki czterech zbiorów nie usuwają ograniczeń planu badawczego.

## 35. Wnioski i następny krok

**Główna myśl:** Podsumowujemy potwierdzone wyniki i wyznaczamy dalsze analizy.

Zachowujemy wnioski o jakości modeli, kontroli IG i wrażliwości na perturbację. Po uzupełnieniu ośmiu placeholderów dodajemy tu krótką syntezę XAI czterech zbiorów, opartą na ich porównaniu. Dalsze prace dotyczą użycia przesłanki, e-SNLI, ablacji i odpowiedzi na pytania badawcze w raporcie.

**Uwaga do interpretacji:** Nie przygotowujemy końcowego rankingu metod przed analizą nowych wyników.
