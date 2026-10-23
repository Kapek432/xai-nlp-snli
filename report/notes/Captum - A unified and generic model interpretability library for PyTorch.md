# [Kokhlikyan i in., 2020] Captum: A unified and generic model interpretability library for PyTorch

**Link:** https://arxiv.org/abs/2009.07896 (PDF: https://arxiv.org/pdf/2009.07896), preprint arXiv (w pobranym tekście brak informacji o konferencji czy czasopiśmie)  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (cały tekst, 11 stron wraz z bibliografią). Rysunków (Fig. 1-5) nie widziałem, więc o nich wnioskuję z podpisów i tekstu. W szczególności nie znam wartości infidelity i max-sensitivity dla przykładu z IMDB (w tekście ich nie podano). Praca opisuje stan biblioteki z 2020 r.  
**Grupa tematyczna:** metoda (narzędzie / implementacja)

---

## Problem i teza

Praca przedstawia Captum, otwartą bibliotekę interpretowalności dla PyTorcha, która ma dostarczać **jednolite, ogólne implementacje** algorytmów atrybucji (ważność cech, neuronów i warstw) dla dowolnego modelu i modalności (obraz, tekst, audio, wideo). Autorzy wskazują trzy cechy: wielomodalność, rozszerzalność i łatwość użycia. Dodają też implementacje dwóch metryk oceny atrybucji (infidelity i max-sensitivity) oraz narzędzie wizualizacji Captum Insights. Motywacja: istniejące biblioteki (DeepExplain, Alibi, InterpretML) słabo wspierają PyTorcha, a badania nad interpretowalnością skupiają się na widzeniu komputerowym. Jest to opis narzędzia, a nie praca z nową metodą czy z badaniem jakości metod.

## Metoda

To praca o oprogramowaniu, więc „metoda" to jego konstrukcja i założenia:

- **Trzy rodzaje atrybucji:** _primary_ (wyjście modelu -> wejścia), _layer_ (wyjście -> wszystkie neurony warstwy ukrytej) i _neuron_ (neuron ukryty -> wejścia). Warianty warstwowe i neuronowe to zwykle niewielkie modyfikacje algorytmów podstawowych.
- **Podział algorytmów:** gradientowe i perturbacyjne (zob. Rys. 2). Wymienione m.in.: Integrated Gradients, DeepLift, warianty SHAP (SHAP z DeepLift i Gradient SHAP / expected gradients), Feature Ablation, Occlusion, Saliency, GuidedBackprop, Deconvolution, GradCam i GuidedGradCam (tylko dla modeli konwolucyjnych), Layer Conductance. **W tekście nie ma LIME ani attention rollout** (lista pełna jest na Rys. 2, którego nie widziałem).
- **NoiseTunnel:** wygładzanie atrybucji (SmoothGrad, SmoothGrad Square, VarGrad) do łączenia z większością algorytmów.
- **Baseline (punkt odniesienia):** autorzy podkreślają, że jakość atrybucji w IG, DeepLift, wariantach SHAP, Feature Ablation i Occlusion **zależy od wyboru baseline'u, który użytkownik musi starannie dobrać**. „Baselines express the absence of some input feature" (przykład obrazowy: czarny lub biały obraz). Dla tekstu żadnej rekomendacji nie podano.
- **Jednolite API:** wszystkie algorytmy mają tę samą sygnaturę, co ma ułatwiać porównania i podmianę metod.
- **Skalowalność:** dzielenie wejścia na porcje (chunking) dla algorytmów z wewnętrznym rozszerzaniem wejścia (IG, Layer Conductance, gdzie liczba kroków całkowania mnoży koszt), jednoczesna perturbacja wielu cech w jednym batchu dla metod perturbacyjnych, wsparcie dla `DataParallel`.
- **Metryki oceny (sekcja 3, za Yeh i in. 2019):**
    - **infidelity:** oczekiwana kwadratowa różnica między „przewidywaną" zmianą wyjścia (iloczyn perturbacji i atrybucji) a rzeczywistą zmianą F(x) − F(x − I). Uogólnienie miary sensitivity-n z Ancona i in., oparte na aksjomacie _completeness_ (suma atrybucji = różnica wyjścia między wejściem a baseline'em). Dla atrybucji „globalnych" (IG, DeepLift, Gradient SHAP, które mnożą się przez x − x₀) perturbacja jest wskaźnikiem podzbioru cech,
    - **max-sensitivity:** największa względna zmiana atrybucji przy niewielkiej perturbacji wejścia w kuli L_p o promieniu r, szacowana metodą Monte Carlo. Domyślnie próbkowanie jednostajne z kuli L∞.

## Dane i konfiguracja eksperymentów

Praca nie ma systematycznych eksperymentów, tylko przykłady demonstracyjne:

- **Skalowalność (Tabela 1):** VGG19, jedno wejście 3×224×224, 8 GPU po 16 GB. IG (2990 kroków całkowania): 41,62 s na 1 GPU -> 26,41 s na 4 -> 15,06 s na 8. Feature Ablation: 140,4 s -> 38,39 s -> 22,02 s (spadek ok. 85% przy 8 GPU). **Pomiary dla obrazów, nie dla tekstu.**
- **Tekst (sekcja 4, Rys. 3):** wstępnie wytrenowany klasyfikator binarny na IMDB, IG, wizualizacja wkładu tokenów (zielone = w stronę klasy przewidywanej, czerwone = od niej). Infidelity z perturbacjami z rozkładu normalnego N(0; 0,03), max-sensitivity z kuli L∞ o promieniu 0,03, norma L2. **Model, baseline, sposób agregacji po embeddingach i wartości metryk nie są opisane.**
- **Regresja (Rys. 4):** czterowarstwowy MLP na Boston Housing, Layer Conductance względem ostatniej warstwy, porównanie z wagami (po normalizacji L1), „zgodne" wizualnie.
- **Wielomodalność (Rys. 5):** model VQA, zagregowana ważność modalności (tekst vs obraz), Captum Insights.

## Wyniki i wnioski

- **Jednolity interfejs** dla gradientowych i perturbacyjnych algorytmów atrybucji, który ma ułatwiać porównania i podmianę metod.
- **Skalowanie na wiele GPU** istotnie skraca czas (zob. Tabela 1), ale to wynik dla jednego modelu obrazowego, więc nie przenosi się wprost na nasze modele.
- **Dwie metryki oceny** (infidelity, max-sensitivity) dostępne dla dowolnego modelu PyTorcha i większości algorytmów.
- **Brak wniosków o jakości metod.** Praca nie porównuje algorytmów między sobą i nie twierdzi, że któryś jest lepszy. Autorzy zaznaczają raczej, że ocena atrybucji (jakościowa i ilościowa) jest trudna, a wizualne wyjaśnienia mogą wprowadzać w błąd (za Adebayo i in. 2018), a miary oceny bywają subiektywne lub zależne od dziedziny.

## Ograniczenia

- **Opis narzędzia, a nie badanie.** Nie ma walidacji poprawności atrybucji, porównań z innymi bibliotekami ani testów na zadaniach NLP. Przykład z IMDB jest ilustracyjny. Przykład z regresją to anegdotyczna zgodność z wagami, a nie weryfikacja.
- **Brak wskazówek dla NLP.** Praca nie omawia:
    - jak wybrać baseline dla tekstu (zero, [PAD], [MASK]) ani jak wpływa on na wynik,
    - jak zagregować atrybucje po wymiarach embeddingu do jednej wartości na token,
    - jak zagregować podsłowa do słów,
    - jak obsłużyć pary zdań. To są dokładnie decyzje z naszego planu (Etap 2). W Captum są one po stronie użytkownika.
- **Metryki mierzą co innego niż ERASER.** Infidelity i max-sensitivity używają perturbacji w przestrzeni wejścia (tu: szum gaussowski o skali 0,03 na wejściu numerycznym, dla tekstu na embeddingach), a nie usuwania słów. Nie odpowiadają więc wprost na pytanie „co się stanie, jeśli usuniemy wskazane słowa".
- **Zakres z 2020 r.** Biblioteka mogła się od tego czasu rozwinąć (nowe algorytmy, metryki, wsparcie dla modeli językowych), więc lista algorytmów i API z pracy może być nieaktualna. Do sprawdzenia w bieżącej dokumentacji i w wersji, którą zainstalujemy.
- **Ostrzeżenie o wrażliwości na baseline** jest sformułowane ogólnie i bez rozwiązania.
- **Praca nie wspomina o ograniczeniach samych atrybucji w NLP**, np. o krytyce wierności IG w tekście (zob. notatki o Madsen i in. i Bastings i Filippova).

## Związek z naszym projektem

- [x] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Źródło do cytowania implementacji IG:** Captum jest w planie (Etap 0 i Etap 2: IG na warstwie embeddingów dla LSTM i transformera). Ta praca to właściwa pozycja do cytowania biblioteki w dokumentacji, razem z Sundararajan i in. 2017 (sam algorytm). W `requirements.txt` zapisać wersję Captum, bo biblioteka rozwijała się po 2020 r., a opis w pracy jest historyczny.
- **Baseline dla IG jest decyzją użytkownika, a nie ustawieniem domyślnym.** To wprost potwierdza wątek z notatek o Bastings i Filippova (zera lub [MASK]) i Madsen i in. (padding / puste wejście). W dokumentacji zapisać wybór baseline'u jako decyzję metodologiczną i najlepiej sprawdzić wrażliwość wyniku (co już było w pytaniach z poprzednich notatek).
- **Agregacja do słowa i do wymiaru embeddingu:** praca tego nie rozstrzyga. Zapisać jako własną decyzję w interfejsie wyjaśnień (wymiar embeddingu -> token -> słowo), z rozróżnieniem „suma ze znakiem" (saliency) vs „norma" (sensitivity) opisanym w notatce o Bastings i Filippova.
- **Metryki infidelity i max-sensitivity jako ewentualny dodatek, nie zamiennik ERASER:** infidelity opiera się na completeness i perturbacjach w przestrzeni embeddingów, więc odpowiada raczej na pytanie o zgodność atrybucji z lokalnym zachowaniem modelu. Nie zastępuje comprehensiveness i sufficiency, które usuwają słowa. Max-sensitivity mierzy stabilność przy szumie na wejściu numerycznym, a nasza opcjonalna stabilność to korelacja rang po drobnych zmianach tekstu, czyli perturbacja innego rodzaju. **To do rozważenia, nie decyzja.** Dla modeli bez gradientów (TF-IDF + regresja) i dla LIME/SHAP w ogóle może nie dać się tego zastosować w jednolity sposób.
- **Rozszerzalność a nasz wspólny interfejs:** jednolite API algorytmów Captum pasuje do idei jednego formatu wyniku (lista par słowo-ważność). Captum zwraca atrybucje na poziomie wejścia modelu (embeddingi lub tokeny), więc granularność słów dalej trzeba zapewnić własnym kodem.
- **Zakres:** nie zakładam, że Captum zawiera LIME, SHAP z maskerem tekstowym ani attention rollout (w pracy ich nie ma). W planie te metody realizują `lime`, `shap` i własny kod. Sprawdzić w aktualnej dokumentacji, czy wybrane przez nas algorytmy są dostępne w jednej wersji i czy działają z DistilBERT.
- **Czas działania:** liczby z Tabeli 1 (obraz, 8 GPU) nie nadają się do porównań z naszymi. Wynika z nich tylko jakościowo, że koszt IG rośnie z liczbą kroków całkowania, a perturbacje można batchować. Czas każdej metody mierzymy sami, jak w planie.
- **Różnica w gradientach względem J&W:** Captum liczy gradient po całej ścieżce obliczeń (przez attention), zgodnie z uwagą z notatki o Jain i Wallace, więc wartości nie są wprost porównywalne z ich gradientami z odciętym attention (to wniosek z porównania opisów, nie z tej pracy).

## Cytaty (krótkie, ze stronami)

- "Baselines express the absence of some input feature" (sekcja 2; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Jaki baseline dla IG w DistilBERT ([PAD], [MASK], zerowy wektor embeddingu) i jak bardzo zmienia wierność? Powtórzone z poprzednich notatek, nadal bez odpowiedzi, do sprawdzenia w Etapie 2.
- Jaka wersja Captum będzie użyta i czy API z 2020 r. opisane w pracy zgadza się z aktualnym (np. warstwowy IG na embeddingach transformera)? Sprawdzić w dokumentacji i zapisać wersję.
- Czy infidelity ma sens dla naszych metod, skoro perturbacja jest szumem w przestrzeni embeddingów, a ERASER usuwa słowa? Do ewentualnej decyzji po pierwszych wynikach (opcjonalny dodatek).
- Czy dla LSTM/CNN z zamrożonymi lub trenowalnymi embeddingami Captum dobrze radzi sobie z warstwą embeddingów (potrzebny wariant na warstwie, nie na wejściu)? Do sprawdzenia w praktyce.
- Do przeczytania: Sundararajan i in. 2017 (IG, definicja i aksjomaty), Yeh i in. 2019 (infidelity i sensitivity), Ancona i in. 2018 (sensitivity-n, gradient-based methods), Adebayo i in. 2018 (sanity checks).
- Zweryfikować: numer strony cytatu.