# [Sundararajan i in., 2017] Axiomatic Attribution for Deep Networks

**Link:** https://arxiv.org/abs/1703.01365 (PDF: https://arxiv.org/pdf/1703.01365), ICML 2017 (PMLR 70) **Data czytania:** 2026-10-09 **Status:** przeczytany dokładnie (całość, wraz z dodatkami A i B) **Grupa tematyczna:** metoda (Integrated Gradients)

---

## Problem i teza

Jak przypisać predykcję sieci głębokiej jej cechom wejściowym (atrybucja), skoro empirycznie trudno ocenić, czy dana metoda jest dobra? Autorzy (Google) twierdzą, że błąd w atrybucji może pochodzić z trzech źródeł (zachowanie modelu, artefakty danych po perturbacji, błędna metoda) i żadna znana im ocena empiryczna ich nie rozdziela. Dlatego proponują podejście **aksjomatyczne**: definiują dwa aksjomaty, które każda metoda atrybucji powinna spełniać, pokazują, że większość znanych metod łamie któryś z nich, i wyprowadzają metodę **Integrated Gradients (IG)**, która spełnia oba.

## Metoda

- **Definicja atrybucji:** dla sieci F: R^n -> [0,1], wejścia x i **baseline'u** x′ atrybucja to wektor, w którym a_i jest wkładem cechy x_i w predykcję F(x). Baseline modeluje „brak przyczyny" (intuicja kontrfaktyczna).
- **Dwa aksjomaty podstawowe:**
    - _Sensitivity(a):_ jeśli wejście i baseline różnią się jedną cechą i mają różne predykcje, to ta cecha dostaje niezerową atrybucję. Naruszają ją zwykłe gradienty (np. w obszarze nasycenia ReLU gradient jest zerowy mimo zmiany wyniku), a także deconvolution i guided backpropagation.
    - _Implementation Invariance:_ dwie funkcjonalnie równoważne sieci muszą dać identyczne atrybucje. Naruszają ją DeepLIFT i LRP, bo dyskretne gradienty nie spełniają reguły łańcuchowej (kontrprzykład w dodatku B).
- **IG:** całka z gradientów wzdłuż prostej od baseline'u do wejścia: IG_i(x) = (x_i − x′_i) · ∫₀¹ ∂F(x′ + α(x − x′))/∂x_i dα. Łączy niezmienniczość gradientów z czułością metod z baseline'em.
- **Completeness (własność IG):** suma atrybucji równa się F(x) − F(x′). Własność ta implikuje Sensitivity(a), więc jest jej wzmocnieniem. Przy baseline'ie o wyniku bliskim zeru atrybucje „rozdzielają" wynik na cechy.
- **Unikalność (sekcja 4):** IG to szczególny przypadek _metod ścieżkowych_ (path methods). Za Friedmanem (2004): tylko metody ścieżkowe spełniają jednocześnie Implementation Invariance, Sensitivity(b) (cecha, od której funkcja nie zależy, dostaje zero), Linearity i Completeness. IG jest jedyną metodą ścieżkową zachowującą symetrię (Symmetry-Preserving; dowód w dodatku A).
- **Zastosowanie (sekcja 5):**
    - baseline: czarny obraz dla obrazów, a dla tekstu **wektor zerowy embeddingu** (uzasadnienie: po treningu nieważne słowa mają małe normy, więc „nieważność" odpowiada zeru). Autorzy zalecają sprawdzić, że wynik baseline'u jest bliski zeru, i przestrzegają przed artefaktami baseline'u (np. adwersarialnym baseline'em),
    - aproksymacja sumą Riemanna z m krokami, zwykle **20-300 kroków** (błąd w granicach 5%). Zalecenie: sprawdzić, czy suma atrybucji przybliża F(x) − F(x′), a jeśli nie, zwiększyć m.

## Dane i konfiguracja eksperymentów

Eksperymenty mają charakter jakościowy (demonstracje), bez metryk ilościowych:

- GoogLeNet / ImageNet (porównanie z gradient × obraz),
- retinopatia cukrzycowa (sieć Gulshana i in.),
- **klasyfikacja pytań** (CNN Kim 2014 na WikiTableQuestions, baseline = zerowy embedding): atrybucje zgadzają się z regułami typu „how many", odkrywają nowe („total number" -> odpowiedź liczbowa) i ujawniają niepożądane korelacje („charles" jako wskaźnik pytania tak/nie),
- **tłumaczenie maszynowe** (LSTM, Wu i in. 2016): atrybucje wyrównują tokeny wyjścia z wejściem, baseline to wyzerowane embeddingi wszystkich tokenów **oprócz znaczników początku i końca**, liczba kroków 100-1000 (sieć silnie nieliniowa),
- model chemiczny (grafowy), gdzie atrybucje pomogły wykryć błąd w architekturze (atomy o tym samym typie i liczbie wiązań dostawały identyczne atrybucje).

## Wyniki i wnioski

- Wiele popularnych metod łamie któryś z dwóch aksjomatów, a IG spełnia oba, przy niewielkim koszcie (kilka–kilkaset wywołań gradientu).
- Według autorów **gradienty skupiają się na nieistotnych cechach** (przykład „fireboat" na obrazie), bo łamią Sensitivity.
- Porównanie z LIME: LIME jest niezmienniczy względem implementacji, ale **nie gwarantuje Sensitivity** (lokalny obszar próbkowania może nie wyjść z płaskiego fragmentu funkcji) i jest kosztowny dla gęstych wejść.
- Porównanie z metodą Shapley-Shubik (podstawa SHAP): uśrednia po n! ścieżkach, jest kosztowna i odwiedza kombinacje wejścia i baseline'u, które mogą być poza rozkładem treningowym, co według autorów (spekulacja) może prowadzić do artefaktów. Przykład: dla min(x₁, x₂), baseline (0,0) i wejścia (1,3) IG przypisuje całą zmianę zmiennej krytycznej x₁, a Shapley-Shubik po 1/2. Autorzy uznają wybór między nimi za dość subiektywny.
- Attention jako zamiennik atrybucji ma problem: w LSTM z attention token wpływa na wyjście wieloma torami (komórka pamięci, stan rekurencyjny, attention), więc samo attention daje niepełny obraz.

## Ograniczenia

- **Brak oceny ilościowej:** wszystkie eksperymenty są ilustracjami. Autorzy sami zaznaczają, że ocena empiryczna atrybucji jest trudna, ale jej nie dostarczają.
- **Aksjomaty nie gwarantują wierności empirycznej.** Wykluczają „artefakty metody", ale nie mówią, czy atrybucje odpowiadają temu, czego model faktycznie używa (późniejsza krytyka: wierność IG zależy od zadania, zob. przegląd Madsena i in.).
- **Zależność od baseline'u** i od ścieżki prostoliniowej: punkty na ścieżce mogą być poza rozkładem danych. Baseline zerowego embeddingu dla tekstu nie jest poprawnym wejściem (autorzy to przyznają, argumentują matematycznie).
- **Brak opisu agregacji do poziomu słowa:** praca pokazuje wyniki dla słów w modelu CNN, ale w przeczytanym tekście nie opisuje wprost, jak scalić atrybucje z wymiarów embeddingu ani z podsłów. Dla transformerów (tokeny podsłowowe) to pozostaje na nas.
- **Interakcje cech:** w zakończeniu autorzy zaznaczają, że nie zajmują się interakcjami między cechami ani logiką sieci.
- Praca nie dotyczy transformerów ani zadań z parą zdań (NLI).

## Związek z naszym projektem

- [x] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Metoda:** to źródło pierwotne dla IG, które używamy przez Captum (LSTM i transformer). W dokumentacji cytujemy tę pracę, a nie przeglądy.
- **Decyzje implementacyjne zgodne z pracą (do zapisania jako decyzje metodologiczne):**
    - baseline dla tekstu: wektor zerowy embeddingu jako rekomendacja autorów. W tłumaczeniu maszynowym wyzerowano wszystkie tokeny poza znacznikami początku i końca, co sugeruje, żeby dla transformera zostawiać tokeny specjalne ([CLS], [SEP]). Przegląd Madsena mówi o baseline'ie z paddingu, więc warto świadomie wybrać i opisać jedną wersję, najlepiej z krótkim sprawdzeniem, że wynik baseline'u jest bliski zeru,
    - liczba kroków: zakres 20-300 (nieliniowe sieci mogą wymagać więcej, w pracy do 1000), z kontrolą completeness: suma atrybucji ≈ F(x) − F(x′). W Captum odpowiada temu wskaźnik zbieżności (_convergence delta_), do potwierdzenia w dokumentacji,
    - **agregacja po wymiarach embeddingu** (moja uwaga, wynikająca z Completeness): suma po wymiarach zachowuje własność sumowania się do F(x) − F(x′) na poziomie tokenów, a norma ją traci (i gubi znak). Warto to uwzględnić przy wyborze agregacji i porównywać z wyjaśnieniami o znaku, zgodnie z wcześniejszą uwagą z notatki o przeglądzie Madsena.
- **Argument do dyskusji:**
    - motywacja podejścia aksjomatycznego (nie da się rozdzielić błędów modelu, danych i metody) wspiera nasz wybór oceny opartej na wierności z kontrolą losową,
    - uwaga o artefaktach perturbacji (Samek i in.: spadek wyniku może wynikać z nienaturalnych wejść) to zastrzeżenie do comprehensiveness / sufficiency, które warto wprost opisać w ograniczeniach (zob. notatka Ras i in. o Hooker i in.),
    - porównania IG z LIME i Shapleya dają gotowe punkty do dyskusji, dlaczego te metody mogą się rozchodzić (Sensitivity vs perturbacje poza rozkładem, wartości po 1/2 vs całość dla x₁),
    - argument przeciw samemu attention jako atrybucji: uzasadnia dodanie IG do porównania z attention rollout.
- **Tło:** definicja atrybucji z baseline'em, aksjomaty i Completeness do sekcji „stan wiedzy".
- Nowa metryka z tej pracy nie wynika.

## Cytaty (krótkie, ze stron)

- "the all-zero input embedding vector is a good baseline" (sekcja 5; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- **Wyjaśniona niespójność z poprzednimi notatkami:** w oryginale podstawowymi aksjomatami są _Sensitivity(a)_ i _Implementation Invariance_, a _Completeness_ to własność IG, która wzmacnia Sensitivity(a). Ujęcie w notatce Ras i in. jest więc zgodne z oryginałem, a w przeglądzie Madsena „sensitivity i completeness" to uproszczenie.
- Jak najlepiej agregować atrybucje podsłów do słów dla transformera (suma, średnia)? Praca nie rozstrzyga, do sprawdzenia w literaturze lub w dokumentacji Captum.
- Czy baseline z paddingu lub zerowego embeddingu jest sensowny dla pary zdań w NLI (przesłanka i hipoteza)? W pracy nie ma NLI, więc to nasza decyzja metodologiczna do opisania.
- Jak wiele kroków wystarczy dla DistilBERT? Dla silnie nieliniowych sieci autorzy użyli do 1000, więc warto zmierzyć zbieżność na próbce, zanim ustalimy m dla całego zbioru testowego.
- Do przeczytania w kontekście IG: Bastings i in. (wierność IG na zadaniach syntetycznych NLP), Hooker i in. 2019 (ROAR), Friedman 2004 (twierdzenie o metodach ścieżkowych), Enguehard 2023 (Sequential IG dla tekstu).