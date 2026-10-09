# [Lundberg i Lee, 2017] A Unified Approach to Interpreting Model Predictions

**Link:** https://arxiv.org/abs/1705.07874 (PDF: https://arxiv.org/pdf/1705.07874), NIPS 2017 (obecnie NeurIPS) **Data czytania:** 2026-10-09 **Status:** przeczytany dokładnie (tekst główny, s. 1-10); materiał uzupełniający (dowody twierdzeń 1 i 2, algorytm Max SHAP, Supplementary Figure 1) niedostępny w pobranej wersji, więc nieprzeczytany **Grupa tematyczna:** metoda (SHAP)

---

## Problem i teza

Istnieje wiele metod wyjaśniania predykcji złożonych modeli, ale nie wiadomo, jak się do siebie mają i kiedy którą wybrać. Autorzy pokazują, że sześć istniejących metod (LIME, DeepLIFT, LRP, Shapley regression values, Shapley sampling values, Quantitative Input Influence) ma tę samą postać modelu wyjaśniającego (**additive feature attribution**), a w tej klasie istnieje **jedno** rozwiązanie spełniające trzy pożądane własności: wartości Shapleya. Tę miarę nazywają SHAP i proponują nowe, wydajniejsze metody jej szacowania (Kernel SHAP, Deep SHAP).

## Metoda

- **Pojęcie modelu wyjaśniającego (sekcja 2):** wyjaśnienie predykcji traktuje się jako osobny, prosty model g działający na uproszczonych wejściach x′ ∈ {0,1}^M, powiązanych z oryginalnym wejściem przez mapowanie x = h_x(x′).
- **Definicja 1 (additive feature attribution):** g(z′) = φ₀ + Σ φᵢ z′ᵢ. Do tej klasy należy m.in. LIME (liniowa regresja z jądrem lokalnym) i DeepLIFT (z własnością _summation-to-delta_).
- **Trzy własności (sekcja 3):**
    - _local accuracy:_ g(x′) = f(x), czyli suma atrybucji i φ₀ odtwarza wynik modelu,
    - _missingness:_ cecha nieobecna (x′ᵢ = 0) ma φᵢ = 0,
    - _consistency:_ jeśli model zmienia się tak, że wkład cechy rośnie lub zostaje taki sam niezależnie od pozostałych cech, jej atrybucja nie może spaść.
- **Twierdzenie 1:** tylko wartości Shapleya spełniają Definicję 1 oraz własności 1-3. Wniosek autorów: metody niebazujące na Shapleyu łamią local accuracy i/lub consistency.
- **SHAP values (sekcja 4):** wartości Shapleya funkcji warunkowej f_x(z′) = E[f(z) | z_S], gdzie S to zbiór cech obecnych. Autorzy zaznaczają, że większość modeli nie radzi sobie z dowolnym wzorcem brakujących wartości, więc f(z_S) przybliża się wartością oczekiwaną. Dwa uproszczenia: **niezależność cech** (Eq. 11) i **liniowość modelu** (Eq. 12).
- **Kernel SHAP (Linear LIME + Shapley):** Twierdzenie 2 podaje jądro, funkcję straty i regularyzację (Ω = 0), przy których ważona regresja liniowa odtwarza wartości Shapleya. Jądro π(z′) = (M−1) / (C(M,|z′|) · |z′| · (M−|z′|)) ma wagę nieskończoną dla pustego i pełnego zbioru, co wymusza φ₀ = f_x(∅) i f(x) = Σ φᵢ. Heurystyczne wybory LIME (jądro, strata, regularyzacja) nie odtwarzają wartości Shapleya, więc LIME może łamać local accuracy i/lub consistency. Złożoność regresji: O(2^M + M³).
- **Metody specyficzne dla modelu:** Linear SHAP (φᵢ = wⱼ(xⱼ − E[xⱼ])), Max SHAP, **Deep SHAP** (DeepLIFT z mnożnikami opartymi na wartościach Shapleya, zakłada niezależność i liniowość).
- Metody niezależne od modelu przybliżone przez niezależność cech to Shapley sampling values i Quantitative Input Influence.

## Dane i konfiguracja eksperymentów

Eksperymenty są niewielkie i nie dotyczą tekstu:

- **Efektywność (Fig. 3):** drzewo decyzyjne wyjaśniane dla jednej instancji (10 cech; 3 aktywne cechy ze 100), porównanie Kernel SHAP, Shapley sampling i LIME względem prawdziwej wartości Shapleya, 200 powtórzeń na rozmiar próby.
- **Zgodność z intuicją (Fig. 4):** Amazon Mechanical Turk, dwa proste modele (wynik „choroby" zależny od gorączki i kaszlu; podział zysku według maksimum), 30 i 52 uczestników. Porównanie LIME, DeepLIFT, SHAP z ludzkimi przypisaniami.
- **MNIST (Fig. 5):** CNN (dwie warstwy konwolucyjne, dwie gęste, softmax), 50 tys. próbek dla Kernel SHAP i LIME, maskowanie 20% pikseli wskazanych przez metodę, aby zmienić klasę z 8 na 3, 20 losowych obrazów.

## Wyniki i wnioski

- Kernel SHAP daje dokładniejsze oszacowania przy mniejszej liczbie wywołań modelu niż próbkowanie Shapleya, zwłaszcza z regularyzacją. LIME zbiega do wartości **różniących się istotnie** od wartości Shapleya.
- Wyjaśnienia SHAP są dużo bliższe ludzkim przypisaniom niż LIME i DeepLIFT w obu prostych scenariuszach, a Deep SHAP rozwiązuje problem funkcji max (max pooling) w DeepLIFT.
- Na MNIST metody lepiej przybliżające wartości Shapleya (SHAP, nowy DeepLIFT) lepiej wskazują piksele odpowiedzialne za różnicę między klasami (zmiana log-odds po maskowaniu).
- Główny wniosek koncepcyjny: SHAP jest wspólnym mianownikiem tych metod, a własności 1-3 są kryterium ich oceny.

## Ograniczenia

- **Założenie niezależności cech:** Kernel SHAP i Shapley sampling przybliżają warunkowe wartości oczekiwane przez rozkład brzegowy, co dla skorelowanych cech (np. słowa w zdaniu) oznacza ocenę modelu na nierealistycznych kombinacjach. Autorzy to sygnalizują, ale nie badają.
- **Koszt:** dokładne obliczenie wymaga 2^M koalicji, a regresja O(2^M + M³). W praktyce potrzebne jest próbkowanie. Liczba próbek i dobór tła są parametrami, których wpływ nie jest tu analizowany.
- **Brak eksperymentów z tekstem lub transformerami**, brak opisu maskowania słów i brak ilościowej oceny wierności na modelach NLP. Walidacja opiera się na prostych modelach zabawkowych (kilku cechach) i na zgodności z ludzką intuicją przy małych próbach ludzi.
- **Własności aksjomatyczne ≠ wierność:** spełnienie local accuracy i consistency nie mówi, czy wyjaśnienie odpowiada temu, czego model używa (zob. krytyka perturbacyjnych metod w przeglądzie Madsena i in.).
- **Deep SHAP** zakłada liniowość i niezależność. Efekty interakcji między cechami pozostawione jako przyszłe prace.
- Dowody (materiał uzupełniający) nie były dla mnie dostępne.

## Związek z naszym projektem

- [x] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Metoda:** to źródło pierwotne SHAP. Cytujemy je przy opisie metody (z `shap`). Dokładna wersja estymatora z biblioteki (np. Partition SHAP z maskerem tekstowym) **nie pochodzi z tej pracy**, więc jej opis trzeba wziąć z dokumentacji i przeglądów (np. Madsen i in.).
- **Relacja LIME-SHAP:** Kernel SHAP to „LIME z jądrem Shapleya, bez regularyzacji". To dobry punkt do sekcji stanu wiedzy i do dyskusji, dlaczego LIME i SHAP mogą dawać różne rankingi słów (heurystyczne jądro i rzadkość K-LASSO u Ribeiro i in. vs wagi z Twierdzenia 2).
- **Relacja SHAP-IG (moje wnioski ze zestawienia prac):** obie metody mają własność sumowania do różnicy wyników: IG do F(x) − F(x′) względem jednego baseline'u (Sundararajan i in.), SHAP do f(x) − E[f(z)] względem rozkładu tła. Warto zapisać, że baseline/tło są elementem, który różni te metody, i opisać nasz wybór (maskowanie słów).
- **Decyzje implementacyjne do zapisania:**
    - **definicja „brakującego słowa" (mapowanie h_x):** autorzy zaznaczają, że modele zwykle nie obsługują brakujących wartości, więc brak się aproksymuje. Dla nas to wybór maskera (np. pusty token / [MASK] dla transformera, inne rozwiązanie dla LSTM/CNN). Wybór opisujemy jako decyzję metodologiczną,
    - **liczba próbek vs koszt:** zgodnie z ryzykiem z „Planu realizacji" SHAP stosujemy na podzbiorze testowym i mierzymy czas. Z pracy wynika, że liczba wywołań modelu decyduje o dokładności, więc warto sprawdzić zbieżność na kilku instancjach,
    - **agregacja podsłów do słów:** ponieważ atrybucje są addytywne (local accuracy), sumowanie wartości podsłów w obrębie słowa zachowuje sumę, co jest spójne z naszym wymogiem jednolitej granularności (moja uwaga, do potwierdzenia przy konkretnym maskerze).
- **Argument do dyskusji:** założenie niezależności cech i ocena modelu na „sztucznych" kombinacjach słów to to samo zastrzeżenie co dla LIME i usuwania słów w comprehensiveness / sufficiency (poza rozkładem). Warto je opisać raz, wspólnie dla metod perturbacyjnych.
- Metryki ani zbioru danych stąd nie bierzemy.

## Cytaty (krótkie, ze stron)

- "The best explanation of a simple model is the model itself" (s. 2)

## Pytania i wątpliwości

- Jaki estymator stosuje `shap` dla tekstu i jak działa jego masker (Partition SHAP, wartości Owena, to nie jest w tej pracy)? Do sprawdzenia w dokumentacji i przeglądzie Mosca i in. 2022 o SHAP w NLP.
- Jak wybrać tło / sposób maskowania dla LSTM/CNN, żeby wejście zamaskowane było „poprawne"? Praca tego nie rozstrzyga.
- Czy wartości SHAP i LIME na naszych modelach faktycznie się rozchodzą tak, jak sugerują Fig. 3 i teoria? To można sprawdzić na baseline'ie regresji logistycznej (Linear SHAP daje φᵢ = wⱼ(xⱼ − E[xⱼ]), więc mamy rozwiązanie analityczne do porównania).
- Dla którego M przechodzimy z dokładnego do próbkowanego SHAP? Zależy od długości tekstów (SST-2 vs IMDB), do zmierzenia.
- Materiał uzupełniający (dowody i Max SHAP) do otwarcia, jeśli będziemy chcieli cytować szczegóły Twierdzenia 2.