# [DeYoung i in., 2020] ERASER: A Benchmark to Evaluate Rationalized NLP Models

**Link:** https://arxiv.org/abs/1911.03429 (PDF: https://arxiv.org/pdf/1911.03429), pobrana wersja v2 z 24.04.2020, ACL 2020 (informacja z pamięci, w pobranym tekście tylko wzmianka o recenzentach ACL, do potwierdzenia)  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (tekst główny, tabele 1-6 i dodatki A-C). Rysunków (Fig. 1-2) nie widziałem, opieram się na ich podpisach i opisie w tekście.  
**Grupa tematyczna:** ocena wyjaśnień (metryki wierności i zgodności z człowiekiem) / dane (benchmark, w tym e-SNLI)

---

## Problem i teza

Prace nad „racjonalizacją" modeli NLP (wskazywanie fragmentów tekstu uzasadniających predykcję) powstawały na różnych zbiorach i z różnymi metrykami, więc nie dało się porównywać postępów. Autorzy proponują ujednolicony benchmark (siedem zbiorów z ludzkimi adnotacjami „rationales", w jednym formacie) i startowy zestaw metryk: zgodność z ludzkimi rationales oraz wierność (comprehensiveness i sufficiency). Zastrzegają, że metryki to „rozsądny początek", a nie ostateczna odpowiedź, zwłaszcza dla wierności, i że tablica wyników ma nie faworyzować żadnej metryki.

## Metoda

To nie nowa metoda wyjaśniania, tylko benchmark i metryki. Dla nas kluczowa jest sekcja 4.

- **Zgodność z człowiekiem (plausibility, sekcja 4.1):**
    - dla wyborów dyskretnych: IOU na poziomie tokenów (trafienie, gdy nakładanie z którymkolwiek rationale > 0,5), F1 z częściowych trafień oraz token-level precision/recall/F1,
    - dla ocen ciągłych (soft): **AUPRC** z przesuwania progu po ważnościach tokenów.
- **Wierność (faithfulness, sekcja 4.2)**, za Yu i in. 2019 i Zaidan i in. 2007 (contrast examples). Niech m(x)_j to prawdopodobieństwo klasy j przewidzianej dla oryginału, r_i to rationale (wybrane tokeny):
    - **comprehensiveness** = m(x_i)_j − m(x_i \ r_i)_j (spadek pewności po usunięciu rationale, wyżej = lepiej),
    - **sufficiency** = m(x_i)_j − m(r_i)_j (spadek pewności, gdy zostawimy tylko rationale, niżej = lepiej).
    - Obie liczone dla **klasy przewidzianej na oryginale**. Wartości ujemne są możliwe (np. po usunięciu rationale model jest pewniejszy).
- **Z ocen ciągłych do rationale:** wersja prosta: bierzemy top-k_d tokenów, gdzie k_d = średnia długość rationale ludzkich w danym zbiorze. Wersja zagregowana (**AOPC**, wzór 3): średnia po koszykach top 1%, 5%, 10%, 20%, 50% tokenów wg ważności. Autorzy wskazują też podobieństwo do pomysłu z Samek i in. 2016 (usuwanie w kolejności rang) i do ROAR (Hooker i in. 2019), przy czym ROAR retrenuje model, a ERASER używa tego samego modelu.
- **Punkt odniesienia:** te same metryki dla losowych ważności (średnia z 10 uruchomień).
- **Modele bazowe (sekcja 5):** (a) hard selection: Lei i in. 2016 (maska uczona REINFORCE) oraz modele pipeline (ekstraktor + klasyfikator trenowane osobno, w tym BERT-to-BERT), (b) soft scoring: BERT + BiLSTM + addytywne attention (dla bardzo długich tekstów GloVe + LSTM), z ważnościami z **attention, prostego gradientu i LIME**.

## Dane i konfiguracja eksperymentów

- **Siedem zbiorów (Tabela 1):** Evidence Inference, BoolQ, Movie Reviews, FEVER, MultiRC, CoS-E, e-SNLI. Średnia długość dokumentu od ok. 16 tokenów (e-SNLI) i 28 (CoS-E) do ok. 4760 (Evidence Inference).
- **Ważne dla nas:**
    - **e-SNLI** (Camburu i in. 2018): rationale zaznaczane na poziomie słów. Zasady adnotacji: dla _entailment_ min. jedno słowo w przesłance, dla _contradiction_ min. jedno słowo w obu zdaniach, dla _neutral_ tylko w hipotezie. W ERASER przesłanka i hipoteza są osobnymi dokumentami. Rationale w e-SNLI uznano za „comprehensive" w zasadzie domyślnie (oznaczenie w Tabeli 1). Zgodność ludzi: Cohen κ = 0,743, F1 = 0,799 (Tabela 2, 3 adnotatorów).
    - **Movie Reviews** to zbiór Zaidana i Eisnera (recenzje z korpusu Pang i Lee, średnio ok. 774 tokenów), a **nie** SST-2. Dla SST-2 ani IMDB ERASER nie ma rationales.
    - Rozmiary e-SNLI: Tabela 1 podaje 911 938 / 16 449 / 16 429, ale to chyba liczby dokumentów. Tabela 5 podaje liczby instancji: 549 309 / 9823 / 9807 (train/val/test). Z tekstu nie wynika to wprost, ale tak to czytam.
- **Podział:** zbiory publicznie dostępne w standardowym formacie, podziały rozłączne wg dokumentów źródłowych (wyjątek BoolQ).
- **Szczegóły treningu:** bert-base-uncased, BiLSTM 128, Adam, lr 2e-5 dla modeli typu Lei (Dodatek C).

## Wyniki i wnioski

- **Hard selection (Tabela 3):** modele „faithful by construction", oceniane tylko pod kątem zgodności z człowiekiem. Nadzór rationale zwykle poprawia zgodność z ludzkimi rationales, ale słabo koreluje z jakością predykcji. Żaden model nie pasuje do wszystkich zbiorów naraz (różne długości dokumentów i rationales).
- **Soft scoring (Tabela 4, komp. ↑ / suff. ↓, AOPC):**
    - **LIME** ma najwyższą comprehensiveness w 6 z 7 zbiorów i najniższą sufficiency w 6 z 7 (wyjątek w obu: Evidence Inference, gdzie lepszy jest gradient). Autorzy piszą, że LIME „wypada szczególnie dobrze" pod względem wierności,
    - **attention** ma w tekście opis „lepsze AUPRC, ale gorsza wierność" (spójnie z plausible-but-not-faithful, Zhong i in. 2019). Tabela jest bardziej zróżnicowana (zob. e-SNLI niżej),
    - **e-SNLI (BERT+LSTM, F1 0,960):** attention: comp. 0,105 / suff. 0,583, gradient: 0,180 / 0,472, LIME: 0,437 / 0,389, **losowe: 0,081 / 0,487**. Czyli attention ma sufficiency **gorszą niż losowe** (0,583 vs 0,487), a gradient jest tylko minimalnie lepszy od losowych (0,472). AUPRC dla e-SNLI: attention 0,395, gradient 0,416, LIME 0,513, losowe 0,357. Tu attention **nie** ma przewagi w zgodności z człowiekiem, więc ogólne zdanie z tekstu nie zachodzi dla każdego zbioru.
    - Dla modeli ze słabą jakością końcową (Evidence Inference, BoolQ: F1 0,43 i 0,47) różnice między metodami i losowością są marginalne, bo i uporządkowanie tokenów jest słabe.
    - Zakres wartości zależy od zbioru: losowa sufficiency to 0,330 dla Movies i 0,487 dla e-SNLI, więc surowe liczby AOPC nie są porównywalne między zadaniami bez punktu odniesienia.
- **Wniosek autorów:** zgodność z człowiekiem (plausibility) i wierność to osobne osie, a metoda dobra w jednej nie musi być dobra w drugiej. Potrzebne są modele, które rationalizują na różnych poziomach granularności.

## Ograniczenia

- **Sami autorzy:** metryki wierności są „pierwszą wersją". Wymagają dyskretyzacji (wyboru k), a pomiar wierności uznają za problem otwarty. Powołują się na Jacovi i Goldberg 2020 (wierność na skali ciągłej, nie binarnej).
- **Usuwanie tokenów a OOD:** paper nie dyskutuje wprost problemu, że usunięty tekst jest poza rozkładem treningowym (porównuje się tylko z ROAR w przypisku). Ten zarzut pojawia się w notatce o Bastings i Filippova (Hooker i in. 2019) i dotyczy też tej metryki.
- **Nieopisane w tekście (do sprawdzenia w kodzie `eraserbenchmark`):**
    - czym „usunięcie" jest technicznie dla BERT (wycięcie tokenów, maska, [PAD]?),
    - jak zaokrąglane są koszyki procentowe dla krótkich tekstów,
    - jaka wersja „simple gradient" (norma? gradient × input?) i jakie parametry LIME,
    - czy wzór 3 faktycznie uśrednia po koszyku k = 0 (bez usuwania, wkład zerowy). Sumowanie od k = 0 z mianownikiem |B| + 1 sugeruje to, ale przy 5 koszykach dałoby dzielenie przez 6 zamiast 5. To moja interpretacja, nie jest to jasne z tekstu.
- **Brak powtórzeń i testów istotności:** modele raportowane jako pojedyncze uruchomienia, losowy baseline ma średnią z 10 uruchomień, ale bez odchylenia w tabeli. Ocena metod to różnice w jednej tabeli.
- **Zakres porównania:** gradient w wersji prostej (nie Integrated Gradients), brak SHAP, brak attention rollout. Modele to BERT+LSTM z attention, nie DistilBERT. Wnioski liczbowe nie przenoszą się wprost na nasze modele.
- **Rationale ≠ jedyna poprawna odpowiedź:** w e-SNLI adnotatorzy mają reguły (np. dla _neutral_ tylko hipoteza), więc zgodność z nimi zależy od tej konwencji.
- **Nierozwiązana niejasność w tekście:** zdanie o ogólnie lepszym AUPRC attention nie zgadza się z liczbami dla e-SNLI i FEVER (attention niżej niż losowe w FEVER: 0,235 vs 0,244).

## Związek z naszym projektem

- [ ] bierzemy metodę
- [x] bierzemy metrykę
- [x] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Źródło metryk rdzenia:** comprehensiveness, sufficiency, koszyki 1/5/10/20/50% i losowe ważności jako punkt odniesienia z naszego planu to wprost AOPC z ERASER (sekcja 4.2, wzór 3). Do dokumentacji: cytować tu jako definicję, a Samek i in. (pixel-flipping) jako koncepcyjnego przodka. Zamyka to też uwagę z notatki o Samek i in. o terminologii (ich „faithfulness/sufficiency" odpowiada raczej comprehensiveness z ERASER).
- **Dwie osie wyjaśnień:** wierność (comp./suff.) i zgodność z człowiekiem (AUPRC, IOU) to osobne osie, tak jak w notatkach o Wiegreffe i Pinter oraz Bastings i Filippova. Wnioski „metoda A lepsza od B" formułować osobno dla każdej osi. W samym ERASER wynik e-SNLI pokazuje, że rankingi mogą się różnić (np. attention lepsze w AUPRC niż w wierności na części zbiorów).
- **Opcjonalny moduł e-SNLI:** ERASER daje gotowy format e-SNLI z ludzkimi rationales (przesłanka i hipoteza jako osobne dokumenty, tokenizacja spaCy) oraz miarę AUPRC. Do rozważenia: zamiast (lub obok) precision@k z planu użyć **AUPRC**, bo jest standardem benchmarku i nie wymaga wyboru k. To do decyzji, nie ustalenie.
- **Decyzja dla NLI (do zapisania jako decyzja metodologiczna):** reguły adnotacji e-SNLI (dla _neutral_ rationale tylko w hipotezie, dla _entailment_ tylko w przesłance) są argumentem do tego, jak perturbować parę zdań i jak liczyć zgodność. Jeśli ważności liczymy na obu zdaniach, to dla _neutral_ tokeny przesłanki zawsze będą „fałszywie pozytywne" względem ludzi. Trzeba to uwzględnić przy interpretacji.
- **Dane SST-2/IMDB:** ERASER nie ma rationales dla SST-2 ani IMDB (Movie Reviews to inny, mały zbiór: 2000 recenzji). Zgodność z człowiekiem w naszym projekcie możliwa więc tylko dla NLI. Dla sentymentu zostaje wierność.
- **Praktyczne ryzyko dla koszyków k%:** dla krótkich tekstów (e-SNLI ok. 16 tokenów na dokument, SST-2 to też krótkie zdania) top 1% i 5% to mniej niż jeden token. Potrzebna reguła zaokrąglania (np. co najmniej 1 token), zapisana razem z wynikami. To wniosek z liczb w paperze, a nie opis z paperu.
- **Wersja k_d:** ERASER dopuszcza też wariant „top-k_d", gdzie k jest średnią długością ludzkich rationales. Dla e-SNLI to bardzo małe k (rationale średnio ok. 1,8 tokenu na instancję wg Tabeli 5, kolumna Evidence Lengths). Można dodać jako wariant porównawczy, jeśli starczy czasu.
- **Raportowanie względem losowości:** różnice zakresów między zbiorami (np. losowa sufficiency 0,330 vs 0,487) przemawiają za raportowaniem wyników _razem z_ losowymi wartościami i np. różnicą metoda − losowe. Pomysł do rozważenia (nie decyzja), zgodny z uwagami o punkcie odniesienia z Wiegreffe i Pinter.
- **Argument do dyskusji o attention:** ERASER wpisuje się w linię Jain i Wallace, Serrano i Smith: attention jako wyjaśnienie bywa plausible, ale nie faithful. Dla e-SNLI wynik nie jest jednoznaczny (attention bije losowe w AUPRC, ale sufficiency 0,583 jest gorsza od losowej). To BERT+LSTM z additive attention, nie rollout, więc dla rollout w DistilBERT to nadal hipoteza.
- **Oczekiwania wobec LIME i gradientów:** w ERASER LIME wypada najlepiej pod względem wierności, a prosty gradient często niewiele lepiej niż losowe. Nie przenosić tego na IG i SHAP, których tu nie ma. Hipoteza do porównania na naszych krzywych.
- **Zakres vs nasz plan:** ERASER nie obejmuje SHAP, IG ani rollout, więc te metody oceniamy sami. Modele hard-selection (Lei i in., pipeline) są poza zakresem projektu, można je wspomnieć w stanie wiedzy jako alternatywę „faithful by construction".
- **Powiązanie z notatką o Hooker i in.:** ERASER przyznaje, że jego AOPC nie retrenuje modelu (w przeciwieństwie do ROAR). To dodatkowy argument do sekcji ograniczeń metryk.

## Cytaty (krótkie, ze stronami)

- "How best to measure rationale faithfulness is an open question" (sekcja 4.2; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Jak dokładnie w kodzie ERASER liczony jest AOPC (koszyk k = 0, zaokrąglanie koszyków, sposób „usunięcia" tokenów)? Do sprawdzenia w repozytorium `jayded/eraserbenchmark` przed implementacją własnych metryk, żeby nasze liczby były zgodne z definicją.
- Czy AUPRC, czy precision@k dla zgodności z e-SNLI? Do decyzji w Etapie 3 (jeśli moduł e-SNLI wejdzie).
- Czy w ERASER (i u nas) „usunięcie" słowa dla modelu typu DistilBERT to wycięcie, maska czy [PAD]? Wpływa na wyniki i na zarzut OOD. Do zapisania jako decyzja i najlepiej sprawdzenia wrażliwości.
- Dlaczego attention ma bardzo wysokie AUPRC (ok. 0,5) w Evidence Inference i BoolQ, a prawie losowe w innych zbiorach? W tekście brak wyjaśnienia, więc nie wnioskuję.
- Do przeczytania: Jacovi i Goldberg 2020 (jak definiować i oceniać wierność), Hooker i in. 2019 (ROAR), Camburu i in. 2018 (e-SNLI), Yu i in. 2019 (źródło comprehensiveness/sufficiency).
- Zweryfikować: dane konferencji (ACL 2020), numer strony cytatu, liczby instancji e-SNLI (Tabela 1 vs Tabela 5).