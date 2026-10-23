# [Ribeiro i in., 2016] "Why Should I Trust You?": Explaining the Predictions of Any Classifier

**Link:** https://arxiv.org/abs/1602.04938 (PDF: https://arxiv.org/pdf/1602.04938), KDD 2016, DOI 10.1145/2939672.2939778 **Data czytania:** 2026-10-09 **Status:** przeczytany dokładnie (całość) **Grupa tematyczna:** metoda (LIME, SP-LIME)

---

## Problem i teza

Modele ML są w większości czarnymi skrzynkami, a użytkownik, który ma na ich podstawie działać, musi im ufać. Autorzy rozróżniają zaufanie do **pojedynczej predykcji** i zaufanie do **modelu jako całości**. Proponują LIME, metodę wyjaśniania predykcji dowolnego klasyfikatora przez lokalne przybliżenie go interpretowalnym modelem, oraz SP-LIME, który wybiera reprezentatywny zestaw wyjaśnień, żeby dać globalny obraz modelu. Teza: samo accuracy na zbiorze walidacyjnym jest złym wskaźnikiem zaufania (wyciek danych, przesunięcie rozkładu), a wyjaśnienia pomagają to wykryć.

## Metoda

- **Wymagania wobec wyjaśnień:** interpretowalność (z uwzględnieniem ograniczeń użytkownika), **lokalna wierność** (wyjaśnienie odpowiada zachowaniu modelu w otoczeniu instancji; lokalna wierność nie oznacza globalnej), model-agnostyczność (model traktowany jak czarna skrzynka).
- **Reprezentacja interpretowalna ≠ cechy modelu.** Dla tekstu to binarny wektor obecności/nieobecności słów, nawet jeśli klasyfikator używa np. embeddingów. Dla obrazów to obecność superpikseli.
- **Sformułowanie:** ξ(x) = argmin_g∈G L(f, g, π_x) + Ω(g), gdzie L to lokalnie ważony błąd aproksymacji, π_x miara bliskości, a Ω(g) kara za złożoność wyjaśnienia.
- **Wersja praktyczna (sparse linear):**
    - próbkowanie: losowe wyłączanie niezerowych elementów x′ (liczba wyłączeń też losowa), odtworzenie próbki w oryginalnej reprezentacji i pobranie predykcji f(z) jako etykiety,
    - waga próbki: jądro wykładnicze π_x(z) = exp(−D(x,z)²/σ²), z odległością **cosinusową dla tekstu** i L2 dla obrazów,
    - Ω jako limit K niezerowych wag. Rozwiązanie przybliżone przez **K-LASSO**: Lasso (ścieżka regularyzacji) wybiera K cech, potem metoda najmniejszych kwadratów ustala wagi,
    - K stałe w pracy (w eksperymentach K = 10), jego dobór pozostawiony na przyszłość,
    - koszt zależy od czasu liczenia f(x) i liczby próbek N: random forest (1000 drzew), N = 5000, poniżej 3 s na laptopie; jedna predykcja sieci Inception ok. 10 min.
- **SP-LIME (sekcja 4):** wybór B instancji (budżet uwagi użytkownika), tak aby zmaksymalizować pokrycie ważnych cech przez zbiór wyjaśnień (macierz W, globalna ważność I_j = √Σ|W_ij|). Problem NP-trudny, zachłanna aproksymacja (submodularność) z gwarancją 1 − 1/e.

## Dane i konfiguracja eksperymentów

- **Symulowani użytkownicy:** recenzje produktów, książki i DVD (po 2000 instancji, podział 1600/400, zbiory Blitzera i in.). Modele: drzewo decyzyjne, regresja logistyczna (L2), kNN, SVM z jądrem RBF (wszystkie na bag-of-words) oraz random forest (1000 drzew) na **uśrednionym word2vec**. Baseline'y wyjaśnień: parzen (gradient globalnego przybliżenia), greedy (zachłanne usuwanie cech, które najbardziej wpływają na klasę, aż predykcja się zmieni) i losowy. K = 10, N = 15 000.
- **Ludzie (Mechanical Turk):** 20 newsgroups, klasy „Christianity" vs „Atheism", SVM RBF. Zewnętrzny zbiór „religion" (819 stron na klasę z DMOZ) do oceny realnej generalizacji. B = 6 wyjaśnień, 100 użytkowników na ustawienie.
- **Wilk vs husky:** 27 studentów magisterskich ML, celowo źle wytrenowany klasyfikator (wilki tylko na śniegu).

## Wyniki i wnioski

- **Wierność (recall prawdziwie ważnych cech)** dla klasyfikatorów interpretowalnych (rzadka regresja logistyczna i drzewo, maks. 10 cech na instancję): LIME 92,1% (LR) i 97,0% (DT) dla książek, 90,2% i 97,8% dla DVD. Dla porównania parzen 72,8% / 78,9% (książki), greedy 64,3% / 37,0%, losowy 17,4% / 20,6%.
- **Zaufanie do predykcji:** symulowany użytkownik odrzuca predykcje oparte na „niegodnych zaufania" cechach (losowe 25% cech). F1 LIME 91,8-96,7 (zależnie od modelu i zbioru), parzen 81,7-94,3, greedy 45,0-58,1, losowy ok. 14-15.
- **Wybór modelu:** SP-LIME wypada najlepiej, szczególnie przy małej liczbie obejrzanych instancji.
- **20 newsgroups jako przykład nieufności:** SVM ma 94% accuracy na zbiorze testowym, ale wyjaśnienia pokazują, że decydują słowa takie jak „Posting", „Host", „Re" (słowo „Posting" występuje w 22% przykładów treningowych, 99% z nich w klasie „Atheism"). Na zewnętrznym zbiorze religion trafność wynosi 57,3% (a dla „oczyszczonego" modelu 69,0%, przy 88,6% na oryginalnym podziale).
- **Ludzie:** niespecjaliści potrafią wybrać lepszy klasyfikator na podstawie wyjaśnień (wyniki od 68% do 89%, najlepiej SP + LIME) i poprawić model przez usuwanie cech (3 rundy, ok. 3,6 min na rundę, rośnie trafność na zbiorze religion).
- **Wilk vs husky:** zaufanie do złego modelu spadło z 10/27 do 3/27, a wskazanie śniegu jako cechy wzrosło z 12/27 do 25/27.

## Ograniczenia

- **Wierność oceniana tylko na modelach interpretowalnych** (z „złotym" zbiorem cech), a dla złożonych modeli nie ma żadnej niezależnej weryfikacji. Eksperymenty zaufania opierają się na sztucznie wybranych „niegodnych zaufania" cechach.
- **Wyjaśnienie przez słowa jako obecne/nieobecne** nie uchwyci zachowań, które nie sprowadzają się do tej reprezentacji (przykład autorów: sepia -> „retro" na superpikselach). Rzadki model liniowy może nie być wierny, jeśli model jest silnie nieliniowy nawet lokalnie. Autorzy proponują szacować wierność na próbkach Z, ale tego nie robią.
- **Parametry nieeksplorowane:** K stałe, kernel width σ i liczba próbek N dobierane w ramach hiperparametrów, bez analizy wrażliwości. Losowość próbkowania uważana za mało groźną dzięki ważeniu (bez pomiaru stabilności).
- **Baseline'y są słabe/stare:** parzen i greedy. Brak porównania z innymi metodami (IG, SHAP powstały później).
- **Koszt:** dla obrazów ok. 10 min na predykcję.
- Praca nie omawia par zdań (NLI), modeli kontekstowych ani transformerów. Perturbacja przez usuwanie słów daje często nienaturalne teksty (to moja uwaga, nie autorów).
- Mała próba w eksperymencie husky vs wilk (27 osób), sami autorzy to zaznaczają.

## Związek z naszym projektem

- [x] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Metoda:** to źródło pierwotne dla `LimeTextExplainer`. W dokumentacji opiszemy LIME za nim, nie za przeglądami. Reprezentacja interpretowalna na poziomie słów (obecność/nieobecność) jest naturalnie zgodna z naszym wymogiem jednolitej granularności na poziomie słów.
- **Decyzje implementacyjne do zapisania:** liczba próbek N, liczba cech K, szerokość jądra σ i odległość (cosinusowa dla tekstu), stałe ziarno losowe. Domyślne wartości biblioteki `lime` (z pamięci: N = 5000, K = 10, σ = 25) trzeba potwierdzić w jej dokumentacji.
- **Uwaga do metryk wierności (moja):** wyjaśnienie LIME jest rzadkie (K niezerowych wag), więc słowa poza wybranymi K mają wagę zero i ranking dla top-k% (np. 20%, 50%) bywa niepełny. Warto ustawić K na liczbę słów w tekście albo zdecydować, jak rozstrzygać remisy, i zapisać to jako decyzję metodologiczną.
- **Opcjonalny test poprawności (do rozważenia):** protokół z sekcji 5.2 (recall cech uznawanych za ważne przez model interpretowalny) można zastosować do naszego baseline'u TF-IDF + regresja logistyczna, bo jego wagi są znanym punktem odniesienia. Pozwala sprawdzić, czy nasze LIME i SHAP „zgadzają się z modelem", który znamy w całości.
- **Powiązanie z wcześniejszymi notatkami:**
    - w pracy Mersha i in. wyjaśniany jest model na uśrednionym word2vec, a autorzy tłumaczą wyniki „częstością słów". Ribeiro i in. wprost mówią, że reprezentacja interpretowalna (słowa) jest inna niż cechy modelu (embeddingi) i właśnie tak działa LIME, więc wyjaśnienie dotyczy tej reprezentacji, a nie cech modelu,
    - przykłady z 20 newsgroups (nagłówki, nazwy autorów) pochodzą stąd, a Mersha i in. tylko je powtórzyli,
    - zarzut Sundararajana i in., że LIME nie gwarantuje Sensitivity, oraz uwagi Ras i in. (brak gwarancji, koszt) mają tu swoje źródło w założeniach LIME (lokalna aproksymacja liniowa, próbkowanie).
- **Argument do dyskusji:** „greedy" z tej pracy (usuwanie cech aż predykcja się zmieni) to ta sama intuicja co usuwanie słów w comprehensiveness, a oceny wierności przez perturbację mają wspólne zastrzeżenie (nienaturalne wejścia). Praca dobrze uzasadnia też, że accuracy nie wystarcza do oceny modelu, co motywuje potrzebę metod XAI i ich oceny.
- Zbiór danych ani modele stąd nie pochodzą.

## Cytaty (krótkie, ze stron)

- "local fidelity does not imply global fidelity" (sekcja 2; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Jak stabilne są wyjaśnienia LIME między uruchomieniami (ziarno, N)? Praca tego nie mierzy, a to jedna z naszych opcjonalnych analiz stabilności.
- Jak ustalić K, żeby nie przyciąć rankingu słów w metrykach top-k%? Do zdecydowania i opisania.
- Jak zdefiniować perturbację LIME dla NLI (usuwanie słów w przesłance, hipotezie czy w obu)? W pracy nie ma par zdań, to nasza decyzja metodologiczna z „Planu realizacji".
- Do sprawdzenia: wartości domyślne `lime` (N, K, σ) i sposób obsługi odległości dla tekstu w bibliotece.
- Do przeczytania w kontekście LIME: Lundberg i Lee 2017 (SHAP, porównanie z LIME), prace o niestabilności LIME (np. Alvarez-Melis i Jaakkola 2018) oraz Slack i in. 2020 (ataki na LIME/SHAP) wspomniane w przeglądzie Madsena i in.
