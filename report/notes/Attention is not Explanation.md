# [Jain i Wallace, 2019] Attention is not Explanation

**Link:** https://arxiv.org/abs/1902.10186 (PDF: https://arxiv.org/pdf/1902.10186v3), NAACL 2019 (informacja z pamięci, w pobranym tekście brak danych o konferencji, do potwierdzenia)  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (tekst główny wraz z dodatkami A-D). Rysunków (Fig. 1-8) nie widziałem, więc wnioski o nich opieram na opisie w tekście i podpisach. W dodatku D nie widać podświetleń, więc przykładów adversarial heatmap nie oceniałem.  
**Grupa tematyczna:** attention / ocena wyjaśnień (czy attention jest wyjaśnieniem)

---

## Problem i teza

W NLP często zakłada się (wprost lub domyślnie), że wagi attention pokazują, które słowa „odpowiadają" za predykcję. Autorzy zauważają, że to założenie nie było formalnie sprawdzone, i testują je na dwóch oczekiwanych własnościach: (i) attention powinno korelować z innymi miarami ważności cech (gradienty, leave-one-out), (ii) alternatywne rozkłady attention powinny dawać inne predykcje (a jeśli nie, to są równie dobrymi „wyjaśnieniami"). Teza: dla modeli rekurencyjnych (BiLSTM) żadna z tych własności nie zachodzi konsekwentnie, więc standardowych modułów attention nie należy traktować jako wyjaśnień. Pytają o **wierność** (_faithfulness_, dlaczego model podjął decyzję), a nie o czytelność dla człowieka.

## Metoda

To nie jest nowa metoda wyjaśniania, tylko zestaw testów diagnostycznych dla attention.

- **Model:** embedding -> enkoder (głównie BiLSTM, dla kontrastu „average": embedding + projekcja liniowa + ReLU, a w materiale dodatkowym CNN) -> attention nad stanami ukrytymi -> warstwa gęsta. Dwie funkcje podobieństwa: addytywna (Bahdanau) i skalowany iloczyn skalarny. Dla SNLI attention liczone jest nad słowami przesłanki, z zapytaniem (query) z reprezentacji hipotezy.
- **Korelacja z ważnością cech (sekcja 4.1, Alg. 1):**
    - gradient wyjścia po wejściu (słowo = suma po słowniku z indykatorem), wartość bezwzględna. **Graf obliczeń jest odcięty na module attention**, czyli gradient pokazuje zmianę predykcji przy _ustalonym_ attention (dodatek B uzasadnia to tym, że tak odpowiada się na pytanie „co jeśli lekko zmienię słowo, a uwaga na nie się nie zmieni"),
    - leave-one-out (LOO): TVD między predykcją z usuniętym słowem a oryginalną,
    - korelacja rang: Kendall τ między attention a ważnością (osobno dla każdej instancji).
- **Permutacja attention (4.2.1, Alg. 2):** 100 losowych permutacji wag attention przy **niezmienionych stanach ukrytych h**, miara to mediana TVD względem oryginalnej predykcji.
- **Adversarial attention (4.2.2, Alg. 3):** szukanie k rozkładów attention maksymalnie różnych od oryginału (suma JSD do oryginału plus różnorodność między sobą), przy ograniczeniu TVD wyjścia ≤ ε (ε = 0,01 dla klasyfikacji, 0,05 dla QA). Relaksacja z karą (λ = 500), optymalizacja Adamem. Miara wynikowa: ε-max JSD (górna granica JSD to ok. 0,69). Wszystko przy ustalonych parametrach modelu θ i stanach h, zmienia się tylko rozkład attention.
- **Miary:** TVD dla zmiany wyjścia, JSD dla różnicy rozkładów attention.

## Dane i konfiguracja eksperymentów

- **Klasyfikacja binarna:** SST (neutralne odfiltrowane, 1-2 vs 4-5, czyli to samo co SST-2), IMDB, tweety o skutkach ubocznych leków (ADR), 20 Newsgroups (hokej vs baseball), AG News (World vs Business), dwa zadania na notatkach MIMIC (cukrzyca, anemia ostra vs przewlekła).
- **QA:** CNN (cloze) i trzy zadania bAbI. **NLI:** SNLI.
- **Modele:** BiLSTM (embedding 300, ukryty 128), warianty CNN i „average", FastText lub GloVe (dla MIMIC embeddingi trenowane na korpusie). Jakość BiLSTM (F1 / accuracy / micro-F1 zależnie od zadania): SST 0,81, IMDB 0,88, SNLI 0,78. Wyniki dla CNN i „average" są dla klasyfikacji porównywalne.
- Wszystko liczone na zbiorach testowych. Wyniki dla additive attention, dla scaled dot-product „generalnie porównywalne". Pełny zestaw wykresów jest w interaktywnym dodatku online.

## Wyniki i wnioski

- **Korelacja z gradientami i LOO (Tabela 2, BiLSTM):** umiarkowana lub słaba. Średnie Kendall τ_g: SST ok. 0,38-0,40, IMDB 0,37, SNLI 0,36-0,42, 20News tylko 0,08-0,13. Dla LOO podobnie (SST ok. 0,33, SNLI ok. 0,43-0,44). Odsetek istotnych korelacji zależy głównie od długości tekstu (IMDB, MIMIC ok. 1,00 mimo słabych τ, SST ok. 0,5-0,6, SNLI ok. 0,5-0,6). Autorzy zaznaczają, że przy długich tekstach istotność wynika z liczby próbek, a nie z siły korelacji.
- **Enkoder „average" korelacje ma wyraźnie wyższe** (SST ok. 0,69, SNLI ok. 0,53-0,59). Autorzy tłumaczą to tym, że w BiLSTM attention liczone jest na stanach ukrytych, które zależą od wielu słów, a wynik pokazuje się na słowach wejściowych.
- **Gradienty i LOO zgadzają się ze sobą wyraźnie lepiej niż z attention** (różnica ok. 0,2-0,25 w τ, wyjątkiem jest SNLI dla LOO). To argument autorów przeciw tezie, że niska korelacja to tylko szum z nieistotnych słów.
- **Permutacja:** dla wielu instancji z dużą maksymalną wagą attention losowe przemieszanie wag prawie nie zmienia wyjścia (przykład z Fig. 1: mediana różnicy 0,006). Wyjątek: klasa pozytywna w zadaniu Diabetes, gdzie kilka słów jest „wysokoprecyzyjnymi" wskaźnikami klasy.
- **Adversarial attention:** dla znacznej części instancji istnieje rozkład bardzo odległy od oryginału (ε-max JSD blisko górnej granicy 0,69), który zmienia predykcję o mniej niż ε. Zależność od „szpiczastości" oryginalnego attention jest tylko słabo ujemna (Fig. 8), więc nawet wysoka waga nie gwarantuje, że słowo jest niezbędne. Znów wyjątek: Diabetes.
- **Wniosek:** attention poprawia jakość modeli, ale jako wyjaśnienie jest w najlepszym razie wątpliwe, szczególnie z enkoderem, który splata wejścia w przestrzeni ukrytej. Dla prostego enkodera „average" zachowanie jest lepsze.

## Ograniczenia

- **Tylko BiLSTM i proste attention (plus warianty CNN i average).** Brak transformerów i self-attention, brak wielogłowicowego attention, brak architektur dwukierunkowych typu BiAttentive (autorzy wprost je wyłączają). Wniosków **nie wolno przenosić** na DistilBERT/BERT bez sprawdzenia.
- **Miary odniesienia nie są „prawdą":** gradient i LOO też bywają zawodne (autorzy powołują się na Feng i in. 2018), a ile korelacji „powinno" być, jest, jak sami przyznają, subiektywne.
- **Kendall τ po wszystkich słowach** może być zaszumiony przez nieistotne słowa (autorzy to przyznają). Dopuszczają, że zgodność może być wysoka tylko dla top-k cech, ale tego nie badają, bo trudno zdefiniować k i porównywać niezgodne zbiory. **To dokładnie ta sytuacja, którą mierzą nasze krzywe top-k%.**
- **Adversarial attention przy ustalonym h:** pokazuje, że istnieje alternatywna „heatmapa" dająca tę samą predykcję, ale nie, że model mógłby ją naturalnie wygenerować (autorzy zauważają, że takie wagi mogą być mało prawdopodobne pod parametrami modułu attention). Dopuszczają też, że istnieje wiele równie sensownych wyjaśnień, i wtedy attention jako „wystarczające", ale nie wyczerpujące uzasadnienie byłoby do obrony. Zastrzeżenie to dotyczy interpretacji wyników, a nie błędu w pracy.
- **Brak informacji o powtórzeniach treningu z różnymi ziarnami i o testach istotności** wyników zbiorczych (w tekście ich nie ma, więc nie wiem, czy wyniki różnią się między ziarnami).
- **Brak ewaluacji przez comprehensiveness/sufficiency** i przez adnotacje ludzkie. Poza tym zadania seq2seq poza zakresem.
- Krytyka wobec tej pracy (z pamięci, **do zweryfikowania**): odpowiedzi Wiegreffe i Pinter 2019 oraz Serrano i Smith 2019 (osobne notatki dopiero do zrobienia).

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Tło / motywacja:** źródło dla akapitu o dyskusji „czy attention to wyjaśnienie?" z Etapu 1 i uzasadnienie, dlaczego nie traktujemy surowego attention jako wyjaśnienia. Razem z Abnar i Zuidema (surowe attention w wyższych warstwach jest słabo skorelowane z blank-out, rollout lepsze) i Sundararajanem tworzy spójną linię argumentacji. Autorzy wskazują jako przyczynę splatanie informacji o wielu słowach w stanach ukrytych (Jain i Wallace), a w transformerze to samo zjawisko opisują Abnar i Zuidema jako „token identifiability" (tu opieram się na obu notatkach, nie na dodatkowym źródle).
- **Zastrzeżenie przy cytowaniu:** praca dotyczy BiLSTM z attention. Nasz LSTM/CNN nie ma w planie attention, a attention rollout stosujemy tylko do DistilBERT. Wnioskować można więc „ostrożność wobec attention jako wyjaśnienia", ale nie „rollout nie działa". Dla transformera to hipoteza do sprawdzenia, nie wynik.
- **Zgodność z naszym planem metryk:** praca używa LOO (usuwanie jednego słowa) i korelacji rang, co odpowiada comprehensiveness dla k = 1 słowa i może być uzupełnieniem analizy zgodności metod. Samej metryki nie bierzemy, bo rdzeniem jest ERASER.
- **Opcjonalny pomysł do analizy (do rozważenia, nie decyzja):**
    - Kendall τ między rankingami ważności dwóch metod lub dwóch uruchomień jest prostą miarą zgodności i stabilności, dostępną w `scipy`,
    - TVD jako miara zmiany wyjścia ma sens dla NLI (3 klasy), gdzie sama zmiana prawdopodobieństwa klasy predykowanej bywa niepełna. Do porównania z definicją comprehensiveness/sufficiency z ERASER i do zapisania, którą stosujemy.
- **Różnica w gradientach:** w pracy gradient jest liczony z odciętym grafem na attention. W IG z Captum na embeddingach DistilBERT gradient przepływa przez attention, więc te wartości nie są bezpośrednio porównywalne z τ_g z pracy. Jeśli zestawiamy rollout z IG, trzeba o tym pamiętać (wniosek z porównania opisów, nie z samej pracy).
- **SNLI:** w pracy attention jest liczone tylko nad przesłanką, z hipotezą jako zapytaniem. W DistilBERT mamy jedną sklejoną sekwencję, więc to inna konfiguracja. Praca obejmuje trzy zbiory z naszego planu (SST, IMDB, SNLI). SNLI jest jedynym, dla którego (według tekstu) LOO i gradienty nie zgadzają się ze sobą lepiej niż z attention (wyjątek przy Fig. 3), co jest ciekawą obserwacją do porównania z naszymi wynikami (hipoteza, nie założenie).
- **Dane:** potwierdza, że SST filtrowane do klasyfikacji binarnej jest standardowym punktem odniesienia (zgodnie z naszym SST-2). Zbioru ani modelu stąd nie bierzemy.
- **Powiązanie z wcześniejszymi notatkami:**
    - Samek i in. opisują manipulowanie wyjaśnieniami. Adversarial attention jest pokrewnym, ale innym pomysłem (zmieniamy wyjaśnienie przy ustalonym modelu i predykcji). Nie utożsamiać tych dwóch wyników,
    - brak odpowiedników pełnego „top-k" w pracy pasuje do uwagi z notatki o Samek i in., że oceniając wierność, warto patrzeć na cały przebieg, nie tylko pierwsze procenty.

## Cytaty (krótkie, ze stronami)

- "should not be treated as though they do" (abstrakt, s. 1; numer strony do potwierdzenia z PDF)

## Pytania i wątpliwości

- Czy wniosek (słaba zgodność attention z gradientami i LOO, możliwość adversarial attention) przenosi się na self-attention w transformerach? W pracy tego nie ma. Do sprawdzenia w literaturze (Wiegreffe i Pinter, Serrano i Smith) i empirycznie na korelacji rollout z IG i na krzywych wierności.
- Czy dla top-k% słów zgodność attention z innymi metodami jest wyższa niż dla pełnej rangi? Autorzy zostawiają to otwarte, a my mamy metryki, żeby to zbadać (dla rollout).
- Jak zmierzyć, czy „adversarial" rozkłady są realistyczne? W naszym zakresie nie robimy adversarial attention, ale warto to wspomnieć jako ograniczenie interpretacji.
- Do przeczytania w kontekście attention: Wiegreffe i Pinter 2019 („Attention is not not Explanation"), Serrano i Smith 2019, Brunner i in. 2020 (identyfikowalność, effective attention), Chefer i in. 2021. Grupa „attention" ma teraz dwie notatki (Abnar i Zuidema, Jain i Wallace), więc akapit syntezy lepiej napisać po przeczytaniu przynajmniej jednej z odpowiedzi (Wiegreffe i Pinter), bo bez niej byłby jednostronny.
- Zweryfikować w PDF: numer strony cytatu, dane konferencji (NAACL 2019).