# [Saleem i in., 2022] Explaining deep neural networks: A survey on the global interpretation methods

**Link:** https://doi.org/10.1016/j.neucom.2022.09.129, Neurocomputing 513 (2022) 165-180, open access (CC BY)  
**Data czytania:** 2026-10-10  
**Status:** przeczytany dokładnie (cały tekst, rysunki Fig. 1-10, tabele 1-7, bibliografia przejrzana pod kątem numeracji). Własnych eksperymentów w pracy nie ma, a przykłady (BCM, GA2M, BRL, SpRAy) przytaczam za autorami, bez sprawdzania oryginałów.  
**Grupa tematyczna:** przegląd (taksonomia XAI, metody globalne)

---

## Problem i teza

Autorzy twierdzą, że większość metod XAI dla głębokich sieci jest lokalna (wyjaśnia jedną predykcję) lub wizualna, więc nie pokazuje struktury i logiki całego modelu. Przegląd porządkuje metody **globalne** z ostatnich ok. dziesięciu lat według podziału na ante-hoc (model-specific, wyjaśnialny z konstrukcji) i post-hoc (model-agnostic). Dodatkowo praca wprowadza porządek terminologiczny (white / transparent / black box, understandability / explainability / interpretability, ethical / trustworthy / safe AI). Wniosek końcowy: istniejące metody globalne są kosztowne, często aproksymują czarną skrzynkę, nie ma metody globalnej dla tekstu, a kierunkiem rozwoju mają być deterministyczne modele wyjaśniające.

## Metoda

To przegląd narracyjny. Brak opisu protokołu doboru prac (bazy, zapytania, kryteria włączenia), autorzy piszą tylko, że wybrali "najnowsze i najczęściej cytowane" prace z renomowanych czasopism i konferencji.

- **Trzy wymiary problemu (sekcja 3):** wyjaśnienie wyniku (lokalne), wyjaśnienie modelu (globalne), inspekcja wizualna. Dalej tylko globalne.
- **Taksonomia (Fig. 1, 3, 10):**
    - _scope_: lokalne / globalne, _approach_: backpropagation / perturbacja, _usage_: ante-hoc / post-hoc,
    - w sekcji 5 dodatkowy podział na wyjaśnienia sterowane danymi (perturbacyjne, konceptowe) i sterowane modelem (gradientowe, korelacyjne, np. DeepLIFT),
    - typy "eksplanatorów": saliency map, decision tree, PDP, decision rule, prototype selection, feature importance (Tabela 7).
- **Metody ante-hoc (4.1):** Bayesian Case Model (BCM), GAM / GA2M, Bayes Rule List (BRL), Neural Additive Model (NAM).
    - GA2M: $G(E[y]) = c_0 + \sum_l f_l(x_l) + \sum_{k \neq l} f_{kl}(x_k, x_l)$,
    - NAM: osobna sieć na każdą cechę, wynik to suma funkcji kształtu, z jednostkami ExU $h(x) = f\left(e^{w}(x - b)\right)$.
- **Metody post-hoc (4.2):** SP-LIME, SHAP (w tym TreeExplainer), SpRAy, Global Attribution Analysis (GAA), Automatic Concept-based Explanation (ACE).
    - SHAP: $g(z') = \phi_0 + \sum_{j=1}^{M} \phi_j z'_j$, gdzie $z' \in {0,1}^M$,
    - SP-LIME: wybór zestawu instancji (budżet $B$) z macierzy wyjaśnień lokalnych tak, by zachłannie pokryć jak najwięcej ważnych cech,
    - SpRAy: klasteryzacja spektralna map relewancji z LRP, wykrywa strategie modelu, w tym efekt "Clever Hans",
    - GAA: lokalne atrybucje (LIME, DeepLIFT, IG) są normalizowane $|\delta_w| \circ \frac{1}{\sum_i |\delta_w(i)|}$, porównywane odległością rangową (Kendall tau lub Spearman rho) i grupowane algorytmem k-medoid,
    - ACE: segmenty obrazu, klasteryzacja po odległości euklidesowej, ważność konceptów przez TCAV.
- **Ewaluacja metod XAI (sekcja 2):** rozróżnienie jakościowa (zadowolenie i rozumienie użytkownika) vs ilościowa (na ile wyjaśniacz naśladuje czarną skrzynkę). To nie jest to samo co wierność w sensie ERASER.

## Dane i konfiguracja eksperymentów

Brak własnych eksperymentów. Przywołane studia przypadków (wszystko za autorami):

- BCM: dane syntetyczne ze "smiley faces" (240 obrazków, 3 klastry) oraz badanie z udziałem 24 osób na przepisach, dokładność zrozumienia klastrów 85,9% (BCM) vs 71,3% (LDA).
- GA2M: readmisja szpitalna w 30 dni (3956 cech) i ryzyko zgonu przy zapaleniu płuc (46 cech).
- BRL: ryzyko udaru na bazie MarketScan Medicaid (11,1 mln pacjentów), porównanie z CHADS2.
- SpRAy: klasa "koń" z PASCAL VOC, cztery strategie klasyfikatora (w tym podpowiedzi w postaci znaków wodnych).
- Tabele 2 i 5 zestawiają rok, typ danych, medium wyjaśnienia, framework i typ ewaluacji. Tabele 4, 6 i 7 podają zalety i wady każdej metody w jednym zdaniu, bez źródeł.

## Wyniki i wnioski

Cztery główne wnioski autorów (sekcja 6):

1. Większość metod wyjaśnia sieci lokalnie lub wizualnie, co nie wystarcza do opisu całej architektury.
2. Metody globalne zbudowane na lokalnych (np. GAA) są kosztowne obliczeniowo przy wielu cechach i parametrach.
3. Surogaty (LIME) mogą dobrze przybliżać czarną skrzynkę na jednym podzbiorze danych, a na innych się rozjeżdżać.
4. Metody globalne istnieją dla obrazów i danych tabelarycznych, a **dla tekstu brak takiej, która wyjaśniałaby logikę DNN** (twierdzenie autorów, nie sprawdzałem go).

Dodatkowo: większość metod globalnych opiera się na perturbacji, a brakuje ewaluacji z udziałem ludzi (lay people i eksperci dziedzinowi). Kierunek rozwoju to deterministyczny model matematyczny wyjaśniający każdą decyzję, tańszy i powtarzalny. Autorzy wspominają też o prywatności i poufności modelu jako ograniczeniu wyjaśnialności.

## Ograniczenia

- **Dopasowanie do tytułu:** praca mówi o wyjaśnianiu DNN, ale większość omówionych metod ante-hoc (BCM, GAM, BRL) to modele interpretowalne z konstrukcji, a nie metody wyjaśniające sieć. Tylko NAM jest siecią neuronową. Taksonomia miesza więc "wyjaśnianie sieci" z "używaniem prostszego modelu zamiast sieci".
- **Brak metodologii przeglądu** i brak ilościowego porównania metod. Tabele zalet i wad są jednozdaniowymi opiniami bez wskazania źródeł (np. SHAP ma w Tabeli 6 jednocześnie "Fast implementation" i "Slow computation", SP-LIME ma "less robust" wpisane jako zaleta).
- **Niespójności i błędy redakcyjne**, które obniżają wiarygodność jako źródła szczegółów:
    - numeracja odnośników: BCM jako [75] w tabeli i [86] w tekście, SHAP jako [49] i [52], LRP jako [86], [94] i [44], SpRAy jako [53] (w spisie to Sundararajan i in., czyli IG), Tabela 3 cytuje [82] zamiast pracy o BRL,
    - GAM raz rozwinięty jako "Generative Additive Model",
    - GAM opisany jako "pierwsza próba podejścia model-agnostic", choć w taksonomii jest ante-hoc i model-specific,
    - SHAP i LIME w podrozdziale o globalnych metodach są ujęte jako agregacje wyjaśnień lokalnych, co w praktyce oznacza "globalne przez uśrednianie", a nie pełny opis modelu.
- **Brak tekstu i NLP** (co autorzy sami przyznają w wniosku 4). Żadna z omówionych metod nie jest oceniana na tekście.
- **Nie ma tu wierności** (comprehensiveness / sufficiency), stabilności ani zgodności metod. "Ilościowa ewaluacja" oznacza naśladowanie modelu, nie test, czy wyjaśnienie odzwierciedla zachowanie modelu.
- **Zastrzeżenia do uogólnień:** zdanie, że SHAP jest szeroko używany w medycynie "ze względu na lepsze wyniki od innych metod", nie ma poparcia w pracy.
- Krytyka z literatury: nie znam konkretnych odpowiedzi na tę pracę. Do sprawdzenia przy większym przeglądzie (Guidotti i in. 2018, Arrieta i in. 2020).

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Tło / terminologia:** praca daje uporządkowane słownictwo (lokalne vs globalne, ante-hoc vs post-hoc, model-specific vs model-agnostic, understandability vs explainability vs interpretability), które można wykorzystać w sekcji definicji pojęć. Cytować raczej razem z Guidotti i in. 2018 oraz Arrieta i in. 2020, bo to wtórne źródło z błędami w numeracji odnośników.
- **Uzasadnienie zakresu:** nasz projekt dotyczy wyjaśnień **lokalnych** (IG, LIME, SHAP, attention rollout na poziomie słów). Praca pozwala jasno napisać, że wybieramy tę kategorię i że globalny opis modelu jest poza zakresem. Zgodne z postulatem Bastings i Filippova, żeby jawnie podać cel i użytkownika wyjaśnienia (do zapisania w dokumentacji, nie rozstrzygnięcie).
- **Wniosek 4 jako motywacja (ostrożnie):** teza "brak globalnej metody dla tekstu" może uzasadniać, czemu skupiamy się na lokalnych metodach na tekście. Najpierw trzeba ją zweryfikować w literaturze, nie cytować na wiarę.
- **GAA jako pomysł na analizę zgodności (opcjonalnie):** GAA porównuje wektory atrybucji odległością rangową (Kendall tau, Spearman rho) i grupuje je. To pokrewne temu, co planujemy do porównania metod i stabilności (Kendall tau jak u Jain i Wallace). Klasteryzacja atrybucji słów po wielu instancjach mogłaby być dodatkową analizą, ale to rozszerzenie poza obecny plan. Metodę trzeba by czytać w oryginale (Ibrahim i in. 2019).
- **Ewaluacja:** autorzy rozróżniają ocenę jakościową (człowiek) i ilościową (naśladowanie modelu). Dla nas rdzeniem pozostaje ERASER (comprehensiveness / sufficiency), więc tu trzeba w tekście wyraźnie zaznaczyć, że "ilościowa" w tej pracy znaczy co innego niż nasza wierność, żeby nie mieszać pojęć.
- **Ograniczenie:** nic w tej pracy nie dotyczy transformerów ani attention. Metod ani metryk stąd nie bierzemy.

## Cytaty (krótkie, ze stronami)

- "no global interpretation method for text datasets" (s. 177, sekcja 6, wniosek 4)

## Pytania i wątpliwości

- Czy wniosek 4 jest prawdziwy w 2026 r.? Praca z 2022 r. nie ma przeglądu systematycznego, więc trzeba sprawdzić, czy nie istnieją metody agregujące atrybucje po zbiorze dla tekstu (do przeszukania, nie zakładam odpowiedzi).
- Czy w sekcji stanu wiedzy potrzebujemy w ogóle miejsca na wyjaśnienia globalne, czy wystarczy zdanie o zakresie? Do decyzji zespołu.
- Czy cytować tę pracę, czy raczej Guidotti 2018 i Arrieta 2020 jako źródła taksonomii? Ta praca ma widoczne błędy w odnośnikach.
- Do przeczytania w oryginale, jeśli któraś idea ma wejść do projektu: Ibrahim i in. 2019 (GAA), Lundberg i in. 2019 (TreeExplainer), Lapuschkin i in. 2019 (SpRAy), Ghorbani i in. 2019 (ACE), Agarwal i in. 2021 (NAM).