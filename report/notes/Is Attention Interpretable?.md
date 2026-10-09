# [Serrano i Smith, 2019] Is Attention Interpretable?

**Link:** https://arxiv.org/abs/1906.03731 (PDF: https://arxiv.org/pdf/1906.03731), ACL 2019 (informacja z pamięci, w pobranym tekście brak danych o konferencji, do potwierdzenia). Kod autorów: github.com/serrano-s/attn-tests  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (tekst główny wraz z dodatkiem A, wersja v1 z arXiv). Rysunków (Fig. 3-6, 10-11) nie widziałem, więc wnioski o nich opieram na tekście i podpisach. Tabele w dodatku czytałem w postaci tekstowej.  
**Grupa tematyczna:** attention / ocena wyjaśnień

---

## Problem i teza

Zakłada się często, że wagi attention pokazują, które elementy wejścia model uznał za ważne. Autorzy testują to założenie na już wytrenowanych modelach klasyfikacji tekstu, usuwając wagi attention i patrząc, jak zmienia się predykcja. Ranking ważności sugerowany przez attention to dla nich ranking elementów wejściowych warstwy attention, uporządkowany malejąco według wag. Teza: attention jest co najwyżej zaszumionym predyktorem ważności, a jako ranking ważności nie jest optymalne. Wyniki są mieszane: najwyższa waga zwykle ma większy wpływ niż losowa, ale wiele razy nie ma wpływu prawie żadnego. Praca jest współczesna do Jain i Wallace (2019) i dochodzi do podobnego wniosku inną metodą.

## Metoda

To zestaw testów diagnostycznych, a nie nowa metoda wyjaśniania.

- **Intermediate representation erasure (sekcja 2.1):** klasyfikator uruchamiany jest dwa razy, raz bez zmian i raz po wyzerowaniu wag attention dla podzbioru $I' \subset I$ z renormalizacją pozostałych wag. Renormalizacja ma zapobiec temu, by reprezentacja dokumentu skurczyła się w sposób nigdy niespotykany w treningu. Usuwanie dotyczy **reprezentacji wejściowych warstwy attention** (po enkoderze), nie słów wejściowych. Autorzy świadomie izolują efekt samej warstwy attention od poprzedzającego enkodera.
- **Poziom interpretowalności:** autorzy podkreślają, że testują niski poziom (czy attention wiernie opisuje ważność wielkości pośrednich), a Jain i Wallace testują wyższy (czy attention wystarcza jako holistyczne wyjaśnienie decyzji).
- **Dwie miary ważności:** dywergencja Jensena-Shannona między rozkładem wyjściowym oryginalnym $p$ i zmodyfikowanym $q_{I'}$ oraz **decision flip**, czyli zmiana argmaksu.
- **Test pojedynczej wagi (sekcja 4):** niech $i^*$ będzie elementem o najwyższej wadze, a $r$ losowym innym elementem. Mierzone jest

$$\Delta_{JS} = \mathrm{JS}\big(p, q_{{i^_}}\big) - \mathrm{JS}\big(p, q_{{r}}\big), \qquad \Delta\alpha = \alpha_{i^_} - \alpha_r$$

oraz tabele kontyngencji flipów (czy usunięcie $i^*$ zmienia decyzję, czy usunięcie $r$ zmienia decyzję). Jeśli attention działa, $\Delta_{JS}$ powinno być dodatnie, a przypadki, gdy flip wywołuje tylko $r$, powinny być rzadkie.

- **Test zbioru wag (sekcja 5):** elementy są usuwane od góry rankingu, aż decyzja się zmieni. Mierzony jest ułamek usuniętych elementów. Porównywane są cztery rankingi:
    
    1. attention (malejąco według wag),
    2. losowy,
    3. gradient funkcji decyzyjnej po wagach attention, z funkcją decyzyjną $d(x) = \dfrac{\exp(\max_i x_i)}{\sum_i \exp x_i}$,
    4. iloczyn gradientu i wagi attention.
    
    Autorzy nie traktują gradientu jako wzorca prawdy. Jest to tylko alternatywny porządek, który pozwala znaleźć mniejsze zbiory zmieniające decyzję. Wzorcem idealnym byłby minimalny zbiór, ale przeszukanie wszystkich podzbiorów jest wykładnicze.
    
- **Wykluczenia (sekcja 5.3):** instancje, dla których decyzja nie zmienia się nawet po usunięciu wszystkich elementów (wtedy wyjściem warstwy jest wektor zerowy), oraz instancje o długości sekwencji 1.
    

## Dane i konfiguracja eksperymentów

- **Zbiory:** Yahoo Answers (10 klas, tematy), IMDB (10 klas, oceny, wersja z JMARS), Yelp 2017 (5 klas), Amazon (5 klas). Nie ma zbiorów binarnych ani NLI.
- **Modele:** wzorowane na Hierarchical Attention Network (Yang i in. 2016), z attention addytywnym (Bahdanau):

$$u_i = \tanh(W_\ell h_i + b_\ell), \qquad \alpha_i = \frac{\exp(u_i^\top c_\ell)}{\sum_j \exp(u_j^\top c_\ell)}$$

Testowane są tylko **ostatnie warstwy attention**. Warianty:

- liczba warstw: HAN (attention po słowach, potem po zdaniach) i FLAN (jedna warstwa attention nad wszystkimi słowami),
- enkoder: biGRU (`rnn`), konwolucje (okna 5 i 3 sklejone, `conv`) lub brak enkodera (`noenc`).
- **Trafność (Tabela 3):** na zbiorach 10-klasowych niska (IMDB ok. 45-50%, Yahoo ok. 72-76%, Yelp ok. 58-63%, Amazon ok. 50-57%). Autorzy zaznaczają, że analiza nie zależy od trafności, i że nie osiągnęli wyników z oryginalnego HAN dla Amazon i Yelp.
- Wszystkie 24 modele (4 zbiory × 6 architektur) oceniane są na zbiorach testowych.

## Wyniki i wnioski

- **Pojedyncza waga (HAN-rnn):** $\Delta_{JS}$ jest w większości dodatnie, a ujemne wartości leżą blisko zera i występują głównie, gdy $\Delta\alpha$ jest małe (czyli $i^*$ i $r$ mają prawie równe wagi). Jednak nawet przy $\Delta\alpha \approx 0{,}4$ wiele dodatnich $\Delta_{JS}$ jest bliskich zeru, a wyraźny wzrost pojawia się dopiero, gdy jedna waga zdecydowanie dominuje.
- **Flipy dla pojedynczej wagi (Tabela 2, HAN-rnn):** przypadki, gdy flipuje tylko $i^_$, są kilkukrotnie częstsze od tych, gdy flipuje tylko $r$ (np. IMDB 12,2% vs 1,4%, Yahoo 8,7% vs 1,3%, Amazon 7,6% vs 2,7%, Yelp 8,9% vs 1,9%). Ale w zdecydowanej większości przypadków (ok. 84-90%) ani usunięcie $i^_$, ani $r$ nie zmienia decyzji. Autorzy uznają to za zaskakujące.
- **Zbiory wag (główny wynik):** ranking po attention zwykle prowadzi do flipu szybciej niż losowy, ale w wielu przypadkach znacząco wolniej niż ranking gradientowy i ranking iloczynowy. Dla 10 z 16 modeli z enkoderem (rnn, conv) ranking gradientowy znalazł mniejszy zbiór zmieniający decyzję niż attention dla ponad 50% instancji testowych. Dla każdego modelu z enkoderem przypadków, gdzie gradient wygrywa z attention, było co najmniej 1,6 razy więcej niż odwrotnych. Iloczyn gradientu z attention bywa nieco lepszy od samego gradientu, ale różnica jest mała.
- **Flipy następują późno:** nawet dla FLAN, gdzie attention rozkłada się na setki tokenów, potrzeba usunąć bardzo duży ułamek elementów (mediana dla wielu modeli bliska 1), zanim decyzja się zmieni. Autorzy zauważają, że przez eksponencjalny charakter softmaxa mamy kilka dużych wag i długi ogon bardzo małych, co może wprowadzać w błąd co do tego, co naprawdę decyduje.
- **Rola kontekstualizacji (sekcja 5.6):**
    - FLAN-conv zmienia decyzje wyraźnie szybciej niż FLAN-rnn, co wspiera hipotezę, że dwukierunkowy RNN rozprasza sygnał klasyfikacji z niewielu tokenów na wiele reprezentacji,
    - dla modeli bez enkodera ułamek elementów potrzebnych do flipu gwałtownie maleje, a magnituda attention jest tak samo dobra jak gradient lub lepsza (ranking iloczynowy nadal często wygrywa),
    - losowy ranking radzi sobie tam lepiej niż wcześniej, co autorzy czytają jako bardziej kruche granice decyzyjne.
- **Wniosek autorów:** attention nie jest optymalnym sposobem wskazywania elementów odpowiedzialnych za decyzję, ale w pewnych sensach koreluje z ważnością (najwyższa waga zwykle ważniejsza niż losowa). Mogłoby być interpretowalne w inny sposób, ale jako ranking ważności zawodzi.

## Ograniczenia

- **Zakres autorski (sekcja 6):** tylko klasyfikacja tekstu z 5 i 10 klasami, więc flipy decyzji są nietrywialne. Dla zadań z dużą przestrzenią wyjść (MT, modelowanie języka) flip jest zbyt grubym sygnałem. Używana jest też dość ścisła definicja ważności związana z argmaksem, a nie z wpływem na dowolną klasę.
- **Nie testowano:** multi-head, scaled dot-product, self-attention (autorzy wymieniają je jako warianty, które mogą mieć inne własności), ani niższych warstw attention. Wniosków **nie wolno przenosić** na DistilBERT bez sprawdzenia.
- **Rankingi alternatywne nie są wzorcem prawdy.** Gradient po wagach attention to tylko heurystyka. Minimalnego zbioru autorzy nie znajdują, więc „attention przegrywa z gradientem" znaczy „attention nie znajduje najmniejszego zbioru znanego przez inne rankingi", a nie „attention jest błędne".
- **Poziom analizy:** usuwanie dotyczy reprezentacji po enkoderze, więc praca nie mówi wprost, które **słowa wejściowe** są ważne (sami to zaznaczają). To niższy poprzeczkę niż w Jain i Wallace.
- **Niska trafność modeli** na zbiorach 10-klasowych (np. IMDB poniżej 50%) może wpływać na kruchość granic decyzyjnych. Autorzy twierdzą, że wzorce są takie same dla modeli bliższych oryginalnej trafności.
- **Brak informacji o ziarnach i testach istotności** w pobranym tekście. Pojedynczy losowy element $r$ wprowadza szum (autorzy sami o nim wspominają).
- Krytyka wobec tej pracy (z pamięci, **do zweryfikowania**): Wiegreffe i Pinter 2019 odnoszą się głównie do Jain i Wallace, a Bastings i Filippova (nasza notatka) streszczają całą debatę.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Tło i motywacja:** drugi niezależny głos (obok Jain i Wallace) przeciw traktowaniu surowego attention jako wyjaśnienia. Razem z Abnar i Zuidema oraz Bastings i Filippova grupa „attention" ma już cztery notatki, więc akapit syntezy można napisać (warto jednak przeczytać choć jedną odpowiedź, np. Wiegreffe i Pinter, żeby nie był jednostronny).
    
- **Zastrzeżenie przy cytowaniu:** praca dotyczy HAN/FLAN z attention addytywnym na RNN i CNN, bez transformerów. Mamy attention rollout tylko dla DistilBERT. Wnioskować można „ostrożność wobec attention jako wyjaśnienia", ale nie „rollout nie działa".
    
- **Mieszanie informacji w enkoderze (spójność z innymi notatkami):** wynik conv vs rnn vs noenc jest zbieżny z obserwacją Jain i Wallace (enkoder „average" ma wyższą korelację z gradientami) i z argumentem Bastings i Filippova (reprezentacje, nad którymi liczone jest attention, już mieszają informację). W transformerze kontekst jest globalny od pierwszej warstwy, więc ta hipoteza przewiduje, że surowe attention będzie tam jeszcze słabsze, a rollout próbuje to częściowo naprawić (Abnar i Zuidema). To hipoteza do sprawdzenia na naszych krzywych, nie wynik pracy.
    
- **Pomysł do analizy (do rozważenia, nie decyzja):** miara „ułamek usuniętych elementów do zmiany decyzji" (decision flip) jest uzupełnieniem comprehensiveness z ERASER, bo nie wymaga ustalania $k$ z góry. Zastrzeżenia:
    
    - dla SST-2 (2 klasy) flip jest znacznie łatwiejszy niż w pracy (5-10 klas), a dla SNLI (3 klasy) pośredni, więc wartości nie będą porównywalne z autorami,
    - tu usuwamy słowa wejściowe, a nie reprezentacje po enkoderze, więc to inny test, a efekt OOD przy usuwaniu słów (Hooker i in., por. notatka Bastings i Filippova) nadal obowiązuje.
- **Różnica w gradientach (ważne przy porównaniach):**
    
    - Serrano i Smith liczą gradient funkcji decyzyjnej po **wagach attention**,
    - Jain i Wallace liczą gradient po **wejściu** z odciętym grafem na attention,
    - nasze IG z Captum działa na **embeddingach**, a gradient przepływa przez attention.
    
    Trzech wartości nie wolno utożsamiać ani porównywać wprost z naszymi wynikami (wniosek z porównania opisów, nie z pracy).
    
- **Dane:** potwierdza, że wnioski o attention warto sprawdzać na kilku zbiorach, ale żadnego z naszych zbiorów (SST-2, SNLI) ta praca nie używa.
    
- **Kolejność zadań:** wskazuje też, że ocena ważności zależy od tego, na której warstwie i które elementy usuwamy. W dokumentacji warto zapisać, że ocena wierności ERASER usuwa słowa wejściowe, a nie reprezentacje pośrednie.
    

## Cytaty (krótkie, ze stronami)

- "by no means a fail-safe indicator" (abstrakt, s. 1; numer strony do potwierdzenia z PDF wersji ACL)

## Pytania i wątpliwości

- Czy wynik „po enkoderze zmiany decyzji następują późno, bez enkodera wcześniej" przenosi się na transformer, gdzie każda reprezentacja jest silnie kontekstowa? Do sprawdzenia empirycznie (np. rollout vs IG) i w literaturze (Brunner i in. 2020, Chefer i in. 2021).
- Czy ułamek słów do flipu da się sensownie zdefiniować dla SST-2 i SNLI (mało klas), czy wystarczy ERASER z kilkoma wartościami $k$?
- Jak sformułować w dokumentacji różnicę między ważnością reprezentacji pośrednich a ważnością słów wejściowych (poziomy interpretowalności u Serrano i Smith vs Jain i Wallace)?
- Do przeczytania: Wiegreffe i Pinter 2019 (odpowiedź na Jain i Wallace), Brunner i in. 2020, Jacovi i Goldberg 2020 (definicja wierności), Li i in. 2016 (representation erasure), Feng i in. 2018 (pathologies).
- Zweryfikować: konferencja (ACL 2019), numer strony cytatu, oraz czy w wersji ACL tabele i wnioski nie różnią się od v1 z arXiv.

Sources: [Serrano i Smith, arXiv 1906.03731](https://arxiv.org/pdf/1906.03731)

Jeśli chcesz, napiszę teraz akapit syntezy dla grupy „attention" w Waszym szablonie (Abnar i Zuidema, Jain i Wallace, Serrano i Smith, Bastings i Filippova), z zaznaczeniem, że brakuje jeszcze odpowiedzi Wiegreffe i Pinter.