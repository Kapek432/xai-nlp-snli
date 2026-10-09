# [Slack i in., 2020] Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation Methods

**Link:** https://arxiv.org/abs/1911.02508 (PDF: https://arxiv.org/pdf/1911.02508), AIES 2020 (Nowy Jork, 7-8 lutego 2020, DOI 10.1145/3375627.3375830, dane z nagłówka pobranego tekstu). Kod autorów: https://github.com/dylan-slack/Fooling-LIME-SHAP  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (cały tekst, 7 stron, wraz z bibliografią). Rysunków (Fig. 1-6) nie widziałem, więc wnioski o nich opieram na tekście i podpisach.  
**Grupa tematyczna:** ocena wyjaśnień (odporność LIME i SHAP, atak adversarial)

---

## Problem i teza

Autorzy pokazują, że wyjaśnienia LIME i SHAP, które opierają się na perturbacjach wejścia, można celowo oszukać. Adwersarz, który chce wdrożyć dyskryminujący klasyfikator, może go "obudować" tak, że na danych rzeczywistych zachowuje się dokładnie jak model stronniczy, a na punktach z perturbacji zachowuje się jak niewinny model. Wyjaśnienia wygenerowane przez LIME i SHAP nie wskazują wtedy cechy wrażliwej (np. rasy) jako ważnej. Wniosek: takie wyjaśnienia nie wystarczają do wykrywania dyskryminacji w zastosowaniach wrażliwych.

## Metoda

To atak na metody wyjaśniania, a nie nowa metoda wyjaśniania.

- **Obie metody mają ten sam cel (równanie 1):**

$$\arg\min_{g \in G} \; \mathcal{L}(f, g, \pi_x) + \Omega(g), \qquad \mathcal{L}(f,g,\pi_x) = \sum_{x' \in X'} \left[ f(x') - g(x') \right]^2 \pi_x(x')$$

  gdzie $g$ jest lokalnym modelem liniowym, $X'$ zbiorem perturbacji wokół $x$, $\pi_x$ miarą bliskości, a $\Omega$ karą za złożoność. W LIME $\Omega$ i $\pi_x$ są heurystyczne, w Kernel SHAP wynikają z zasad teorii gier.
- **Scenariusz:** adwersarz ma stronniczy klasyfikator $f$ i próbkę danych $X$ z rzeczywistego rozkładu, a regulator ma dostęp do modelu jako czarnej skrzynki i używa LIME lub SHAP. Adwersarz nie zna samego rozkładu, tylko próbkę.
- **Intuicja:** perturbacje LIME i SHAP leżą poza rozkładem danych (OOD). Na wykresie PCA dla COMPAS (Fig. 1) widać wyraźnie oddzielone chmury punktów oryginalnych i z perturbacji.
- **Klasyfikator obudowany (scaffolding):**

$$e(x) = \begin{cases} f(x), & \text{jeśli } x \in X_{dist} \\ \psi(x), & \text{w przeciwnym razie} \end{cases}$$

  gdzie $\psi$ to klasyfikator niestronniczy.
- **Detektor OOD (`is_OOD`):** punkty z $X$ dostają etykietę False, punkty z perturbacji $X_p$ etykietę True, na sumie $X \cup X_p$ uczy się zwykły klasyfikator. W eksperymentach: Random Forest, 100 drzew.
- **Perturbacje użyte do uczenia detektora:**
    - dla LIME: dodanie szumu $\mathcal{N}(0,1)$ do każdej cechy,
    - dla SHAP: losowy podzbiór cech zastępowany wartościami z rozkładu tła (centra k-means, 10 klastrów).
- **Klasyfikator stronniczy $f$:** w pełni dyskryminujący, decyzja wyłącznie z cechy wrażliwej (rasa dla COMPAS i Communities and Crime, płeć dla German Credit). Autorzy podają demographic parity ratio równe 0.
- **Klasyfikator niewinny $\psi$:** jedna syntetyczna cecha nieskorelowana z cechą wrażliwą (predykcja wprost z niej) albo XOR dwóch takich cech. Dla German Credit użyto istniejącej cechy Loan Rate % Income.

## Dane i konfiguracja eksperymentów

- **Zbiory (tabelaryczne):** COMPAS (6172 rekordów), Communities and Crime (1994), German Credit (1000). Podział losowy 90% / 10%, atak budowany na zbiorze treningowym, ocena na testowym.
- **Wyjaśnienia:** domyślny `LimeTabular` bez dyskretyzacji i domyślny Kernel SHAP z tłem k-means (10 klastrów).
- **Miary:**
    - odsetek punktów testowych, dla których dana cecha (wrażliwa, nieskorelowana) trafia do top-3 rankingu ważności,
    - wierność $e$ względem $f$ na punktach z rozkładu, czyli odsetek zgodnych predykcji,
    - analiza czułości na jakość detektora OOD (F1) na COMPAS,
    - analiza odporności na hiperparametry wyjaśniania.

## Wyniki i wnioski

- **LIME, jedna cecha w $\psi$:** ważność przesunięta z cechy wrażliwej na cechę nieskorelowaną dla 100% punktów testowych (COMPAS, Communities and Crime) i 91% (German, Loan Rate % Income).
- **LIME, dwie cechy w $\psi$:** miejsca 1 i 2 zajmują te cechy dla niemal wszystkich punktów, cecha wrażliwa wchodzi na 3. miejsce tak często jak inne cechy.
- **SHAP, jedna cecha:** 100% (Communities and Crime), 84% (COMPAS), 85% (German).
- **SHAP, dwie cechy:** atak słabszy, cecha wrażliwa znika z 1. miejsca tylko w 67% (COMPAS) i 71% (Communities and Crime) przypadków. Autorzy tłumaczą to własnością *local accuracy*: atrybucje muszą sumować się do różnicy predykcji, więc przy braku jednej dominującej cechy wkład rozkłada się na kilka cech.
- **Wierność $e$ względem $f$:** LIME 100% na wszystkich zbiorach. SHAP gorzej: 75% (Communities and Crime), 80% (German), 91% (COMPAS). Atak na SHAP jest więc droższy w wierności.
- **Jakość detektora OOD (Fig. 5, COMPAS):** przy słabym detektorze atak nie działa i rasa jest wykrywana. Dla LIME atak wymaga dokładniejszego detektora, ale po przekroczeniu F1 ok. 0,8 LIME jest bardzo podatny. SHAP zaczyna reagować już przy F1 ok. 0,45, ale zmiana jest stopniowa i pełne ukrycie wymaga bardzo dobrego detektora.
- **Hiperparametry (COMPAS):** szerokość jądra LIME od $0{,}15\sqrt{M}$ do $0{,}95\sqrt{M}$ (domyślnie $0{,}75\sqrt{M}$) oraz norma $\ell_1$ zamiast $\ell_2$ nie osłabiają ataku. Dla SHAP 5 i 15 klastrów tła działa równie dobrze, a tło złożone z zer wzmacnia atak.
- **Przenoszenie między metodami:** klasyfikatory zaprojektowane przeciw LIME nie oszukują SHAP, a te zaprojektowane przeciw SHAP oszukują LIME w różnym stopniu.
- **Wniosek ogólny:** LIME jest bardziej podatny niż SHAP. Przykłady (Tabela 2, Fig. 6) pokazują współczynnik LIME dla rasy zmieniający się z $-0{,}42$ na $0{,}0$ po ataku.

## Ograniczenia

- **Wyłącznie dane tabelaryczne**, niewielka liczba cech. Brak tekstu, brak modeli neuronowych. Przeniesienie na NLP jest tu hipotezą, nie wynikiem.
- **Silne założenia o adwersarzu:** kontroluje model, ma próbkę danych z rozkładu wdrożeniowego i dopasowuje perturbacje detektora do schematu perturbacji wyjaśniacza. W tekście nie ma testu z zupełnie innym schematem perturbacji niż ten, na którym uczono detektor (sprawdzano tylko szerokość jądra, normę i rozmiar tła).
- **Pokazują możliwość, nie częstość:** praca dowodzi, że takie modele da się zbudować, ale nie, że naturalnie trenowane modele się tak zachowują.
- **Brak obrony:** autorzy zostawiają jako dalszy kierunek zarówno badanie podatności metod gradientowych, jak i budowę odpornych wyjaśnień.
- **Brak informacji o powtórzeniach z różnymi ziarnami i o przedziałach ufności** (w tekście ich nie ma).
- **Wierność SHAP w ataku** jest wyraźnie niższa niż LIME (75-91%), więc "oszukany SHAP" wiąże się z utratą zgodności z $f$.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Scenariusz ataku nas nie dotyczy:** modele trenujemy sami, nie ma adwersarza. Praca jest więc argumentem do dyskusji o ograniczeniach LIME i SHAP (opis ich zależności od perturbacji), a nie ryzykiem dla naszych wyników.
- **Perturbacje poza rozkładem w tekście (hipoteza, nie wynik z pracy):** LIME dla tekstu usuwa słowa, a SHAP z maskerem tekstowym zastępuje tokeny maską, więc powstają teksty nienaturalne. To ten sam mechanizm, który wykorzystuje atak. Wcześniejsze notatki mówią o OOD przy usuwaniu słów (Samek i in., Ribeiro i in., Bastings i Filippova), a ta praca dodaje kolejny, niezależny głos, tym razem z wynikiem eksperymentalnym dla danych tabelarycznych. Do opisania w sekcji ograniczeń metryk ERASER i metod opartych na perturbacjach.
- **Wpływ na metryki wierności (do zapisania jako ostrożność):** comprehensiveness i sufficiency też usuwają słowa, więc ich wartości mogą częściowo odzwierciedlać wrażliwość modelu na OOD, a nie ważność słów. Praca tego nie bada, więc to uwaga interpretacyjna, nie wniosek z niej.
- **Opcjonalny pomysł, poza zakresem (do rozważenia, nie decyzja):** mała kontrola dla SST-2: wytrenować prosty klasyfikator odróżniający oryginalne zdania od perturbacji LIME i sprawdzić, jak łatwo to wykryć. Dałoby to liczbę potwierdzającą (lub nie) intuicję "perturbacje są łatwo wykrywalne" w naszym zadaniu. Robić tylko jeśli będzie zapas czasu.
- **Stabilność (dodatek z Etapu 3):** praca dotyczy celowej manipulacji, a nie zwykłej zmienności LIME i SHAP między uruchomieniami. Nie utożsamiać tych dwóch zagadnień, ale można wspomnieć o niej jako o motywacji do raportowania stabilności.
- **IG i attention rollout:** praca nie bada metod gradientowych i wprost zostawia to jako przyszły kierunek, więc nie wolno z niej wnioskować, że IG jest odporny. Można najwyżej zauważyć, że IG nie opiera się na losowych perturbacjach, ale to nasze rozumowanie, nie wynik pracy.
- **Zgodność z uwagą o LIME vs SHAP:** wynik "LIME bardziej podatny niż SHAP" pasuje do tego, że w planie SHAP stosujemy na podzbiorze (wolniejszy), a LIME szeroko. Samo to nie rozstrzyga, która metoda wypadnie lepiej w wierności.
- **Do akapitu syntezy dla grupy "ocena wyjaśnień":** [Slack i in., 2020] pokazują, że wyjaśnienia perturbacyjne można skutecznie oszukać, bo perturbacje leżą poza rozkładem danych, co jest kolejnym argumentem przeciw bezkrytycznemu traktowaniu LIME i SHAP jako "prawdy". Dla naszych wyników oznacza to, że LIME i SHAP traktujemy jako ocenianą metodę, a nie jako punkt odniesienia.

## Cytaty (krótkie, ze stronami)

- "are not reliable" (abstrakt, s. 1; fragment zdania o metodach opartych na perturbacjach wejścia)

## Pytania i wątpliwości

- Czy perturbacje LIME i SHAP w tekście (usuwanie słów, maski) są równie łatwe do wykrycia jak szum gaussowski w danych tabelarycznych? W pracy tego nie ma, możliwa mała kontrola na SST-2.
- Czy comprehensiveness i sufficiency z ERASER są wrażliwe na ten sam mechanizm OOD? Do sprawdzenia razem z Hooker i in. 2019 (ocena przez usuwanie).
- Czy metody gradientowe (IG) są odporne na podobny atak? Autorzy zostawiają to jako otwarte, więc ostrożnie w sformułowaniach.
- Do przeczytania w kontekście odporności: Ghorbani i in. 2019 (wrażliwość interpretacji na drobne zmiany wejścia, w bibliografii pracy), Dombrowski i in. 2019 i Heo i in. 2019 (manipulacja mapami saliency dla obrazów), Aivodji i in. 2019 (fairwashing).
- Zweryfikować w PDF: numer strony cytatu.