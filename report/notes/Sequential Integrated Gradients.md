# [Enguehard, 2023] Sequential Integrated Gradients: a simple but effective method for explaining language models

**Link:** https://arxiv.org/abs/2305.15853 (PDF: https://arxiv.org/pdf/2305.15853), arXiv v1 z 25.05.2023. Konferencja: do potwierdzenia (w pobranym tekście są sekcje Limitations i Ethics Statement, ale brak nazwy wydarzenia).  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (cały tekst główny wraz z dodatkami A-C). Rysunku 1 nie widziałem, korzystam tylko z jego podpisu. W Tabeli 5 (przykłady) w pobranym tekście zginęło pogrubienie, więc nie wiem, które tokeny wskazały metody.  
**Grupa tematyczna:** metoda (Integrated Gradients, wybór baseline'u)

---

## Problem i teza

Metody ścieżkowe, takie jak Integrated Gradients (IG), interpolują jednocześnie wszystkie słowa zdania między wejściem a baseline'em. Autor zakłada, że interpolowane zdania mogą wtedy tracić sens lub znaczyć coś innego niż oryginał, co psuje wyjaśnienie. Proponuje **Sequential Integrated Gradients (SIG)**: ważność słowa liczy się przy ustalonych pozostałych słowach, interpolując tylko słowo, którego ważność liczymy. Drugi pomysł to zamiana baseline'u z tokenu "pad" na wytrenowany token "mask". Teza: SIG jest wyraźnie lepszy od IG i DIG, a "mask" daje znacznie lepsze wyniki IG niż "pad". Sama motywacja (interpolowane zdania tracą sens) nie jest w pracy badana bezpośrednio.

## Metoda

- **Definicja:** dla słowa $x_i$ baseline $x'^i$ to całe zdanie $x$, w którym tylko pozycja $i$ jest zastąpiona embeddingiem `<mask>`:
    $$\mathrm{SIG}_{ij}(x) = (x_{ij} - x'^i_{ij}) \int_0^1 \frac{\partial F\big(x'^i + \alpha\,(x - x'^i)\big)}{\partial x_{ij}}\, d\alpha$$
    Całkę przybliża się sumą Riemanna (jak w IG).
- **Agregacja:** suma po wymiarach embeddingu $j$, potem normalizacja wyniku przez $\lVert \mathrm{SIG} \rVert$ (rodzaj normy nie jest podany):
    $$\mathrm{SIG}_i(x) = \frac{\sum_j \mathrm{SIG}_{ij}}{\lVert \mathrm{SIG} \rVert}$$
- **Aksjomaty:** implementation invariance, completeness tylko w wersji per słowo:
    $$\sum_j \mathrm{SIG}_{ij}(x) = F(x) - F(x'^i)$$
    Globalnie $\sum_{ij} \mathrm{SIG}_{ij} \neq F(x) - F(\bar{x})$, gdzie $\bar{x}$ to wejście w całości zastąpione baseline'em. Sensitivity wynika z completeness. Symetria zachodzi po wymiarach embeddingu jednego słowa, ale nie w ogólności (kontrprzykład w dodatku A).
- **Baseline "mask" zamiast "pad":** uzasadnienie jest intuicyjne: embedding `<PAD>` nie jest trenowany, więc może leżeć arbitralnie blisko jednych słów i daleko od innych, a `<MASK>` był trenowany do zastępowania dowolnych słów. Dla modeli bez tokenu mask (np. GPT-2) trzeba użyć "pad".
- **Koszt:** osobna ścieżka dla każdego słowa, więc ok. $N$ razy więcej obliczeń niż IG ($N$ to liczba słów). Autor proponuje mniej kroków interpolacji.
- **Dodatek C:** twierdzenie, że ścieżka nie musi być monotoniczna (wbrew założeniu Sanyal i Ren 2021), bo można użyć całki Riemanna-Stieltjesa (za Lundstrom i in. 2022).

## Dane i konfiguracja eksperymentów

- **Modele:** BERT, DistilBERT, RoBERTa (gotowe, dotrenowane, z Hugging Face).
- **Zbiory (tylko sentyment, tylko angielski):** SST2, IMDB (2000 losowych przykładów), Rotten Tomatoes.
- **Konfiguracja:** za Sanyal i Ren 2021. 50 kroków interpolacji dla wszystkich metod, 30 dla DIG (heurystyka GREEDY).
- **Metody porównawcze:** Grad*Inp, DeepLift, GradientShap, IG, DIG.
- **Metryki:** Log-Odds (LO, im niższe tym lepiej), Comprehensiveness (im wyższa tym lepiej) i Sufficiency (im niższa tym lepiej), wszystkie przy usuwaniu lub zostawianiu 20% cech. Szczegółów (czym maskuje się cechy w ewaluacji) praca nie podaje, odsyła do Sanyal i Ren.
- **Sprzęt:** 16 CPU i jeden Tesla T4. SST2 i Rotten Tomatoes ok. 1 h na model, IMDB (2000 przykładów) ok. 5 dni dla BERT i RoBERTa, ok. 2 dni dla DistilBERT.

## Wyniki i wnioski

- **SST2 (Tabela 1), SIG vs IG (LO / Comp / Suff):**
    - DistilBERT: SIG -2,02 / 0,473 / 0,0992, IG -1,96 / 0,445 / 0,151,
    - RoBERTa: SIG -1,62 / 0,440 / 0,216, IG -1,44 / 0,405 / 0,226,
    - BERT: SIG -1,19 / 0,392 / 0,312, IG -0,981 / 0,345 / 0,352.
- **IMDB (Tabela 2):** SIG zwykle lepszy (DistilBERT Suff 0,00409 vs 0,0428), ale dla RoBERTa IG ma wyższą Comp (0,441 vs 0,404) i LO jest praktycznie równe (-1,37 vs -1,35).
- **Rotten Tomatoes (Tabela 3):** wynik mieszany. Dla DistilBERT IG jest nieznacznie lepszy w LO i Comp (-0,540 i 0,341 vs -0,533 i 0,331), a dla RoBERTa w Suff (0,242 vs 0,251). Wyraźnie wygrywa SIG tylko dla BERT.
- **Baseline (dodatek B, Tabele 6-8 vs 1-3):** zmiana z "pad" na "mask" mocno poprawia IG, np. SST2/BERT Comp 0,235 -> 0,345, Suff 0,398 -> 0,352. SIG zmienia się mało (robust). Tu też DIG wypada wyraźnie słabiej z "mask" niż u Sanyal i Ren, co autor czyta jako osłabienie argumentu o dyskretności przestrzeni embeddingów.
- **Koszt (Tabela 4, BERT/SST2):** SIG z 10 krokami (-1,14 / 0,373 / 0,322) przy tym samym koszcie bije IG z $10 \times N$ krokami (-0,998 / 0,351 / 0,352). Duże $\Delta$ (4,82 vs 0,304 dla IG) jest cechą SIG, bo nie spełnia on globalnej completeness. Autor zaleca SIG z mniejszą liczbą kroków dla długich tekstów.
- **Przykłady (Tabela 5):** metody zgadzają się na krótkich zdaniach, a na dłuższych częściej się różnią.

## Ograniczenia

- **Brak niepewności:** pojedyncze uruchomienia, bez odchyleń, ziaren i testów istotności. Przewaga SIG nad IG na SST2 i RT jest rzędu 0,01-0,05 w Comp, co bez oszacowania zmienności trudno ocenić. Sformułowanie "significantly outperforms" w tekście jest mocniejsze niż to, co pokazują tabele (patrz RT i IMDB/RoBERTa).
- **Wąski zakres (autor to przyznaje):** trzy podobne architektury (encoder BERT) i trzy zbiory sentymentu po angielsku. Brak NLI, par zdań, LSTM/CNN, polskiego.
- **Mechanizm niezweryfikowany:** teza, że interpolowane zdania tracą sens, nie jest sprawdzana (np. na jakości lub znaczeniu interpolowanych zdań). Poprawa metryk jej nie dowodzi.
- **Jedna miara wierności, jedno $k$:** 20% cech, bez krzywych w funkcji $k$ i bez miary zgodności z ludźmi.
- **Brak porównania z LIME, SHAP i attention rollout** (LIME jest tylko wymieniony we wstępie), brak pozycji "occlusion" w tabelach.
- **Koszt:** zależny od liczby słów, dni obliczeń na IMDB.
- **Ograniczenia ogólne (Ethics Statement, za Dombrowski i in. 2019, Slack i in. 2021, Mittelstadt i in. 2019):** metody gradientowe są podatne na ataki i mylące poza rozkładem, a przy tym lokalne. Autor nie widzi powodu, by SIG był tu lepszy.
- **Rozszerzenie na modele autoregresyjne** (GPT-2) jest tylko zaproponowane w tekście, nie przetestowane.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Baseline dla IG (otwarta decyzja z notatki Bastings i Filippova):** to jest główna wartość tej pracy dla nas. Dla DistilBERT w Captum warto jako baseline użyć embeddingu `[MASK]` (ewentualnie `[PAD]` jako wariant porównawczy) i zapisać to jako decyzję metodologiczną. Praca podaje dowód, że dla IG wybór ma duże znaczenie (SST2/BERT: Comp 0,235 vs 0,345), więc w Etapie 2 warto zmierzyć wrażliwość wyniku na baseline, na DistilBERT i na naszych zadaniach. Dowód dotyczy sentymentu, a NLI jest tu niesprawdzone.
- **SIG poza zakresem:** nie implementujemy go, bo mamy IG, LIME, SHAP i rollout, a SIG kosztuje ok. $N$ razy więcej od IG. Można go wymienić w stanie wiedzy jako wariant IG dla tekstu, razem z DIG (Sanyal i Ren 2021).
- **Spójność z naszą ewaluacją (moja uwaga, hipoteza):** praca używa tego samego rodzaju metryk co my (comprehensiveness i sufficiency z ERASER), ale tylko dla $k = 20\%$, a my planujemy kilka wartości $k$ i losowe ważności jako punkt odniesienia. Jeśli w ewaluacji słowa usuwamy lub zastępujemy `[MASK]`, a w IG używamy baseline'u `[MASK]`, to metryka i metoda mogą być ze sobą "zgrane", co faworyzuje taki baseline. Trzeba to opisać w ograniczeniach metryk, razem z uwagą o OOD przy usuwaniu słów z notatki Bastings i Filippova.
- **Obserwacja z definicji (moja, do sprawdzenia):** z completeness per słowo wynika, że przy dokładnie policzonej całce suma $\sum_j \mathrm{SIG}_{ij}$ jest równa $F(x) - F(x'^i)$, czyli wynikowi occlusion słowa $i$ z zastąpieniem przez `[MASK]` (przed normalizacją). SIG byłby wtedy droższym, gradientowym sposobem policzenia occlusion (zob. definicję occlusion w notatce Bastings i Filippova). Praca tego nie omawia i nie porównuje się z occlusion. Wypada to potwierdzić przed użyciem w tekście. Jeśli jest prawdziwe, daje argument, by w analizie dodać proste occlusion jako tani punkt odniesienia i by dobre wyniki SIG na metrykach usuwania nie dziwiły.
- **Granularność:** SIG liczy ważności "per słowo", ale praca nie mówi, czy "słowo" to podsłowo BERT-a, czy cała jednostka. U nas obowiązuje agregacja do słów (Plan, Etap 2), więc przy IG nadal trzeba zdecydować i opisać, jak sumować podsłowa.
- **Argument do dyskusji:** wynik "ten sam IG, inny baseline, bardzo inna jakość" pokazuje, że wyjaśnienia IG nie są zadane metodą, tylko metodą razem z jej parametrami. To uzasadnia, dlaczego opisujemy i testujemy wybór baseline'u zamiast przyjmować domyślny.

## Cytaty (krótkie, ze stronami)

- "SIG proves to be a very effective method for explaining language models" (abstrakt; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Czy `[MASK]` jako baseline poprawia IG także dla NLI i dla DistilBERT dotrenowanego przez nas? Do zmierzenia w Etapie 2 (obok `[PAD]`).
- Czym dokładnie maskuje się cechy w metrykach u Sanyal i Ren 2021 i czy to ten sam token co w baseline'ie? Do sprawdzenia w tej pracy, bo wpływa na uczciwość porównania.
- Czy SIG nie sprowadza się do occlusion z `[MASK]` (patrz uwaga wyżej)? Do wyprowadzenia lub sprawdzenia w kodzie `time_interpret`.
- Jaka norma stoi za $\lVert \mathrm{SIG} \rVert$ i czy normalizacja zmienia ranking top-k%? (Przy jednej normalizacji skalarnej ranking się nie zmienia, ale praca tego nie omawia.)
- Do przeczytania: Sanyal i Ren 2021 (DIG, źródło konfiguracji metryk), Sundararajan i in. 2017 (IG, aksjomaty), Hooker i in. 2019 (usuwanie i OOD).
- Zweryfikować: konferencja, numery stron cytatu, zawartość Tabeli 5 (pogrubienia).