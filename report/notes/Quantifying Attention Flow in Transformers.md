
# [Abnar i Zuidema, 2020] Quantifying Attention Flow in Transformers

**Link:** https://arxiv.org/abs/2005.00928 (PDF: https://arxiv.org/pdf/2005.00928v2), ACL 2020 (informacja z pamięci, w pobranym tekście brak danych o konferencji, do potwierdzenia)  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (cały tekst główny wraz z dodatkiem A.1). Rysunków (Fig. 1-4) nie widziałem, więc wnioski o nich opieram wyłącznie na opisie w tekście.  
**Grupa tematyczna:** attention (metoda: attention rollout, attention flow)

---

## Problem i teza

W transformerze informacja z różnych tokenów miesza się z warstwy na warstwę, więc surowe wagi attention w wyższych warstwach nie mówią już, który token wejściowy jest ważny (embeddingi nie są "identyfikowalne" do tokenów, za Brunner i in. 2020). Autorzy proponują dwie metody post hoc, które przeliczają attention między embeddingami na attention do tokenów wejściowych: **attention rollout** i **attention flow**. Teza: obie metody korelują lepiej niż surowe attention z ważnościami z ablacji (blank-out) i z gradientów wejściowych. Autorzy podkreślają, że to narzędzie diagnostyczne i wizualizacyjne, a nie nowy mechanizm poprawiający model.

## Metoda

- **Graf attention:** węzły to tokeny wejściowe i embeddingi ukryte, krawędzie to attention z węzłów warstwy do węzłów warstwy poprzedniej, a wagi krawędzi to wagi attention.
- **Residual connection:** $V_{l+1} = V_l + W_{att}V_l = (W_{att} + I)V_l$, więc do macierzy attention dodaje się macierz jednostkową i renormalizuje:  
    $$A = 0.5,W_{att} + 0.5,I$$
- **Attention rollout:** wagę ścieżki liczy się jako iloczyn wag krawędzi, a wkłady ścieżek sumuje. W praktyce to mnożenie macierzy kolejnych warstw:  
    $$\tilde{A}(l_i) = \begin{cases} A(l_i),\tilde{A}(l_{i-1}) & i > j \ A(l_i) & i = j \end{cases}$$  
    Dla attention do wejścia przyjmuje się $j = 0$. Wagi traktuje się jako proporcje przekazywanej informacji.
- **Attention flow:** graf traktuje się jako sieć przepływową, w której pojemnościami krawędzi są wagi attention. Attention do tokenu to maksymalny przepływ od węzła w wybranej warstwie (źródło) do tokenu wejściowego (ujście). Waga pojedynczej ścieżki to minimum z wag krawędzi, a nie iloczyn. Ścieżek nie można prosto sumować, bo nakładają się na wspólnych krawędziach. Wagi traktuje się jako pojemności, więc metoda liczy maksymalną możliwość propagacji tożsamości tokenu.
- **Złożoność:** $O(d \cdot n^2)$ dla rollout i $O(d^2 \cdot n^4)$ dla flow, gdzie $d$ to liczba warstw, a $n$ liczba tokenów.
- **Głowy:** w eksperymentach attention uśredniono po wszystkich głowach warstwy. Dodatek A.1 opisuje analizę pojedynczej głowy: warstwy poniżej traktuje się jak jednogłowowe (suma głów), bo FFN miesza informację między głowami.

## Dane i konfiguracja eksperymentów

- **Główne zadanie:** przewidywanie liczby czasownika (pojedyncza/mnoga) na zbiorze subject-verb agreement (Linzen i in. 2016). Wejście to zdanie do pozycji czasownika.
- **Model:** własny encoder transformera z blokami GPT-2 bez maskowania, 6 warstw, 8 głów, wymiar 128, token CLS, accuracy 0,96.
- **Odniesienie:** blank-out (zastąpienie każdego tokenu przez UNK i pomiar spadku prawdopodobieństwa poprawnej klasy) oraz gradienty wejściowe. Miara: korelacja Spearmana z attention CLS w danej warstwie, 2000 przykładów testowych. Wartości po $\pm$ prawdopodobnie oznaczają odchylenie standardowe po przykładach (autorzy tego nie precyzują).
- **Dodatkowo:** DistilBERT dotrenowany na SST-2, 100 przykładów, korelacja z gradientami wejściowymi. Oraz jakościowy przykład na pretrenowanym BERT (zamaskowany zaimek, "his" vs "her") bez liczb.

## Wyniki i wnioski

Korelacja Spearmana z blank-out (Tabela 1, model własny):

||L1|L2|L3|L4|L5|L6|
|---|---|---|---|---|---|---|
|Raw|0,69|0,10|-0,11|-0,09|0,20|0,29|
|Rollout|0,32|0,38|0,51|0,62|0,70|0,71|
|Flow|0,32|0,44|0,70|0,70|0,71|0,70|

- Odchylenia standardowe to ok. 0,22-0,52. Dla gradientów (Tabela 2) wzorzec jest ten sam, ale wartości niższe (w L6: raw 0,46, rollout 0,54, flow 0,61).
- Surowe attention jest najlepsze tylko w warstwie 1, a w wyższych warstwach jest niemal jednorodne i słabo skorelowane. Rollout i flow rosną z głębokością. W warstwie 1 rollout i flow są identyczne i różnią się od surowego attention tylko residualem.
- **Flow vs rollout:** flow wypada nieco lepiej. Autorzy tłumaczą to tym, że rollout jest "bardziej restrykcyjny" (daje ostrzejsze wzorce), ale przy wielu upraszczających założeniach ta ostrość nie przekłada się na dokładność. Flow rozmywa wagę na zbiór najbardziej uwzględnianych tokenów.
- **DistilBERT na SST-2 (Tabela 3, L1/L3/L5/L6):** raw 0,12 / 0,09 / 0,08 / 0,09, rollout 0,11 / 0,12 / 0,13 / 0,13, flow 0,11 / 0,11 / 0,12 / 0,14, przy odchyleniach ok. 0,2. Autorzy piszą, że wszystkie metody korelują z gradientami bardzo słabo i że rollout i flow są tylko "nieznacznie" lepsze od surowego attention.
- Przykład z BERT: dla jednego zdania rollout i flow zgadzają się z predykcją modelu, dla drugiego tylko flow.

## Ograniczenia

- **Słaba ewaluacja:** brak miar wierności typu comprehensiveness / sufficiency. Punktem odniesienia są inne metody atrybucji (blank-out, gradienty), a nie weryfikacja tego, czego model używa. Korelacja z gradientami nie jest dowodem wierności, a gradienty same bywają zawodne (zob. notatka o Sundararajanie i in.).
- **Różnice w Tabeli 3 mieszczą się w odchyleniach** (0,13 vs 0,09 przy odchyleniu ok. 0,2), bez testu istotności. Dla modelu najbliższego naszemu (DistilBERT, SST-2) praca w praktyce nie pokazuje przewagi rollout nad surowym attention.
- **Jedno małe, własne środowisko:** główne liczby pochodzą z małego modelu (128 wymiarów) wytrenowanego na zadaniu składniowym. BERT jest tylko jakościowo, 2 przykłady.
- **Silne uproszczenia (autorzy je przyznają):** pomija się normy wektorów wartości, LayerNorm i FFN, a residual modeluje się stałą mieszanką 0,5/0,5. Sami proponują "effective attention" (Brunner i in. 2020) i połączenie z gradientami jako kierunek dalszych prac.
- **Tylko encoder bez maskowania.** Dla dekodera wyniki byłyby obciążone na początkowe tokeny.
- Mierzą tylko attention z tokenu CLS ostatniej warstwy, bez analizy innych klas i zadań.

## Związek z naszym projektem

- [x] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Metoda:** to źródło pierwotne attention rollout, które mamy w planie dla transformera. Cytujemy je przy opisie metody. Attention flow nie jest w naszym zakresie. Można o nim wspomnieć jako o wariancie nieimplementowanym (koszt $O(d^2 n^4)$ jest istotny przy długich recenzjach IMDB, przy SST-2 i SNLI krótkich).
- **Decyzje implementacyjne do zapisania:**
    - dodanie residuala jako $0.5,W + 0.5,I$ i uśrednienie po głowach, tak jak w pracy (w DistilBERT 6 warstw i 12 głów, więc to do opisania, nie kopiujemy konfiguracji z pracy),
    - z którego tokenu bierzemy attention: w pracy CLS ostatniej warstwy, co odpowiada pozycji używanej przez głowicę klasyfikacyjną (do potwierdzenia dla DistilBERT w Hugging Face),
    - praktycznie: wagi attention wymagają `output_attentions=True`, a wydajne implementacje attention mogą ich nie zwracać (do sprawdzenia w używanej wersji `transformers`).
- **Otwarte decyzje, których praca nie rozstrzyga (moje uwagi):**
    - **tokeny specjalne:** [CLS] i [SEP] przejmują znaczną część masy, więc trzeba zdecydować, czy je usuwać i renormalizować do słów. Ich wpływ na ranking top-k% trzeba opisać jako decyzję metodologiczną,
    - **agregacja podsłów do słów:** wiersze macierzy rollout sumują się do 1, więc sumowanie wartości podsłów w obrębie słowa jest spójne z naszym wymogiem jednolitej granularności i zachowuje normalizację (do potwierdzenia przy implementacji),
    - **brak znaku i brak zależności od klasy:** rollout daje nieujemne ważności i, w tej definicji, jedną mapę niezależną od przewidywanej klasy. Dla NLI (3 klasy) i przy porównaniu z IG, LIME i SHAP (które mają znak i są liczone względem klasy) trzeba to uwzględnić w interpretacji. Jest to wniosek z definicji, praca tego nie omawia.
    - **NLI:** praca nie dotyczy par zdań. Attention rollout działa na sklejonej sekwencji [CLS] przesłanka [SEP] hipoteza [SEP], więc ważności obu zdań dostajemy "za darmo", ale trzeba to opisać razem z decyzją o perturbacjach dla LIME/SHAP.
- **Argument do dyskusji:**
    - uzasadnia dlaczego nie używamy surowego attention i dlaczego do porównania dodajemy rollout. Razem z uwagami Sundararajana i in. o niepełności samego attention daje spójny akapit o attention jako atrybucji,
    - Tabela 3 to hipoteza do sprawdzenia: na DistilBERT/SST-2 rollout może być słabo skorelowany z IG i niewiele lepszy od surowego attention. Jeśli nasze krzywe comprehensiveness/sufficiency pokażą podobnie, mamy zewnętrzne potwierdzenie. Jeśli rollout wypadnie dobrze, trzeba to wyjaśnić (inna metryka, inne dane),
    - korelacja z innymi atrybucjami to nie wierność. Warto zestawić to z naszym wyborem ERASER i z faktem, że pierwszy wynik pracy (wysokie korelacje) dotyczy małego modelu na zadaniu składniowym.
- **Tło:** definicja problemu "token identifiability", rollout jako iloczyn macierzy attention z residualem i taksonomia (atrybucja cech, model-specific, post hoc, zob. notatka Calderon i Reichart).
- Metryki ani zbioru danych stąd nie bierzemy. Korelację Spearmana z innymi metodami można ewentualnie dodać do analizy zgodności metod, ale nie jest to rdzeń oceny.

## Cytaty (krótkie, ze stronami)

- "we are making many simplifying assumptions" (sekcja 5, Conclusion; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Czy rollout na DistilBERT dotrenowanym na SST-2 faktycznie jest tylko nieznacznie lepszy od surowego attention? Do sprawdzenia na naszych krzywych wierności i na korelacji z IG.
- Jak traktować [CLS] i [SEP] (usuwać, renormalizować, zostawiać)? Do rozstrzygnięcia i opisania w Etapie 2.
- Czy dla NLI rollout daje sensowny podział między przesłankę i hipotezę, i jak porównywać go z LIME/SHAP, jeśli te perturbują tylko hipotezę?
- Czy różnice rollout vs flow z Tabel 1-2 są istotne? W pracy brak testów statystycznych, a przy takich odchyleniach to nieoczywiste.
- Do przeczytania w kontekście attention (część wymieniona w samej pracy, część z poprzednich notatek): Jain i Wallace 2019 ("Attention is not Explanation"), Wiegreffe i Pinter 2019, Serrano i Smith 2019, Brunner i in. 2020 (identyfikowalność, effective attention) oraz Chefer i in. 2021 (interpretowalność transformerów poza samym attention, już na liście z notatki Calderon i Reichart).
- Grupa "attention" ma na razie tylko tę jedną notatkę. Szablon akapitu syntezy będzie sensowny po 2-3 kolejnych pracach (np. Jain i Wallace, Wiegreffe i Pinter).