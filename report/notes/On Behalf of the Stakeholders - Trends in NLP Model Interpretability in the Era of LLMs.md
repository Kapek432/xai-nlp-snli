# [Calderon i Reichart, 2025] On Behalf of the Stakeholders: Trends in NLP Model Interpretability in the Era of LLMs

**Link:** https://aclanthology.org/2025.naacl-long.29/ (PDF: https://aclanthology.org/2025.naacl-long.29.pdf) **Data czytania:** 2026-10-09 **Status:** przeczytany dokładnie (część główna, s. 656-664); dodatki A-D (m.in. §B, szczegółowy przegląd siedmiu paradygmatów) niedostępne w pobranej wersji, więc nieprzeczytane **Grupa tematyczna:** przegląd

---

## Problem i teza

Istniejące przeglądy interpretowalności NLP są techniczne i pomijają perspektywę **interesariuszy**, czyli tego, komu wyjaśnienie ma służyć. Autorzy (Technion, konferencja NAACL 2025, artykuł długi) odpowiadają na trzy pytania: po co interpretowalność, co interpretujemy i jak. Do tego dokładają analizę trendów z ostatniej dekady. Główna teza: różni interesariusze (programiści NLP vs osoby spoza NLP, np. z medycyny, psychologii, nauk społecznych) potrzebują różnych metod, i to widać w literaturze. Autorzy określają pracę jako „pół stanowisko, pół przegląd".

## Metoda

- **Cztery perspektywy potrzeby interpretowalności:** algorytmiczna (lepsze modele, debugowanie), biznesowa (zgodność z prawem, decyzje, zaufanie), naukowa (odkrycia, hipotezy), społeczna (sprawiedliwość, bezpieczeństwo AI).
- **Definicje (s. 659):** metoda interpretowalności to „wydobycie wglądu w mechanizm systemu NLP". Wyjaśnienie dodatkowo obejmuje komunikację tego wglądu interesariuszom w zrozumiałej formie. Przykład z pracy: obliczenie wartości SHAP to metoda, a ich wizualizacja z biblioteki `shap` wraz z podpowiedzią, jak ją czytać, to już wyjaśnienie. Autorzy powołują się też na Millera: atrybucja to jeszcze nie wyjaśnienie.
- **Sześć własności metod:** wyjaśniany mechanizm (wejście-wyjście, koncept-wyjście, wejście-wnętrze, wnętrze-wnętrze), zakres (lokalny / globalny), czas (post-hoc / intrinsic), dostęp (model-agnostic / model-specific), prezentacja (wyniki liczbowe, wizualizacja, przykłady, tekst) oraz czy metoda jest oparta na przyczynowości.
- **Siedem paradygmatów (Table 1, s. 660):** atrybucje cech, sondowanie (probing), interpretowalność mechanistyczna, zbiory diagnostyczne, kontrfaktyczne, wyjaśnienia w języku naturalnym, modele samowyjaśniające. W atrybucjach cech mieszczą się: perturbacje, gradienty, propagacje, surogaty (LIME/SHAP) i attention.
- **Analiza trendów:** z Semantic Scholar pobrano 14 676 prac, model Gemini 1.5 Pro ocenił trafność po tytule i abstrakcie, zostało ok. 2 tys. Następnie ten sam LLM przypisał każdej pracy paradygmat i własności. Weryfikacja na losowej próbie 100 prac (ręczna adnotacja jednego z autorów): zgodność ponad 90% (dla trafności 96%).

## Dane i konfiguracja eksperymentów

Brak eksperymentów z metodami XAI ani modelami. „Dane" to korpus ok. 2 tys. prac z lat 2015-2024 (do czerwca 2024), porównywany między NLP a innymi dziedzinami (medycyna, psychologia, neuroscience, nauki społeczne, ekonomia itd.) oraz między pracami z LLM i bez. Metryką jest udział procentowy paradygmatów i własności według adnotacji LLM, a nie jakość wyjaśnień.

## Wyniki i wnioski

- **Atrybucje cech są dominującym paradygmatem** zarówno w NLP, jak i poza nim. W NLP ich udział spadł z ok. 45% (2017) do ok. 30% (2024), a udział wyjaśnień w języku naturalnym wzrósł z ok. 10% do ok. 25% (s. 662).
- **W NLP dwie trzecie prac wyjaśnia relację wejście-wyjście.** Poza NLP wyjaśnienia wnętrza modelu (internal-internal) są rzadkie, a mechanistyczna interpretowalność i ataki adwersarialne prawie nie występują.
- **Poza NLP popularne są LIME/SHAP i klasteryzacja.** Autorzy sugerują, że przyczyną jest łatwość użycia i dobre wsparcie w pakietach (LIME, SHAP, scikit-learn). W zaleceniach dodają, że część osób sięga po popularne metody z powodu znajomości bibliotek, a nie dopasowania do potrzeby.
- **Własności (Table 2, s. 663):** w NLP 57,3% prac dotyczy wyjaśnień lokalnych, 84,6% to metody zależne od modelu, a tylko 5,2% opiera się na przyczynowości (poza NLP 1,9%). W medycynie dominują wyjaśnienia lokalne (66,5%), a w neuroscience globalne (75%).
- **Era LLM (Table 3):** w 2024 r. 66,7% prac z NLP używa LLM. Udział wyjaśnień w języku naturalnym wśród prac z LLM wynosi 30,8% w NLP i 48,7% poza NLP.
- **Zalecenia:** jasno wskazywać interesariuszy; pisać przyjazny kod i przewodniki; zbadać wierność wyjaśnień w języku naturalnym (ich wiarygodność jest dyskusyjna); rozwijać metody oparte na konceptach (tylko 2% prac), samowyjaśniające i przyczynowe, bo interesariusze podejmujący decyzje potrzebują wyjaśnień wiernych.

## Ograniczenia

- **To nie jest praca o ocenie wyjaśnień.** Nie porównuje metod ani nie wprowadza metryk wierności. Wierność pojawia się głównie jako postulat (w zaleceniach i przy własności „oparte na przyczynowości").
- **Analiza LLM-em:** adnotacje przez LLM zweryfikowano tylko na 100 z ok. 2 tys. prac i jednej osobie. Autorzy sami zaznaczają możliwe obciążenia i potrzebę nadzoru człowieka. Trafność była oceniana na podstawie tytułu i abstraktu.
- **Tylko tekst:** wnioski nie muszą dotyczyć obrazu ani dźwięku.
- **Podział na „programistów" i „nie-programistów"** jest przybliżeniem (autorzy sami to zaznaczają w przypisie), a próba spoza NLP bywa mała.
- Taksonomia wrzuca do jednej kategorii wszystkie atrybucje cech (gradienty, surogaty, attention), więc dla nas jest zbyt gruba, żeby porównywać metody wewnątrz kategorii.
- Szczegóły §B (opis każdego paradygmatu, ok. 200 prac) są w dodatku, którego nie widziałem.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Tło / wstęp:** cztery perspektywy (s. 658) dobrze uzasadniają motywację projektu. Nasz projekt najbliżej leży perspektywy algorytmicznej (wybór i ocena metod dla modeli), a demo odpowiada raczej użytkownikowi końcowemu. Warto zdefiniować w dokumentacji, dla kogo jest nasze porównanie (zalecenie autorów).
- **Pozycjonowanie naszych metod w taksonomii (do tabeli w sekcji stanu wiedzy):** IG, LIME, SHAP i attention rollout to wszystkie atrybucje cech, lokalne i post-hoc, objaśniające relację wejście-wyjście. Różnią się dostępem: LIME i SHAP są model-agnostic (surogaty), IG i attention rollout wymagają dostępu do modelu (model-specific). Taksonomia nie rozróżnia tego wewnątrz atrybucji, więc dla szczegółów lepszy będzie Madsen i in. (tam z podziałem na gradient / black-box).
- **Rozróżnienie „metoda vs wyjaśnienie" (s. 659)** przyda się w sekcji o demo: liczenie ważności to metoda, a podświetlenie słów z opisem, jak je czytać, to wyjaśnienie.
- **Argument do dyskusji:** autorzy twierdzą, że interesariusze podejmujący decyzje potrzebują wiernych wyjaśnień, a metody przyczynowe są rzadkie. To uzasadnia nasz nacisk na wierność. Czy comprehensiveness / sufficiency można uznać za miary o charakterze przyczynowym (interwencja = usunięcie słów), do sprawdzenia w literaturze, bo praca tego nie rozstrzyga.
- **Popularność LIME/SHAP:** można ją wykorzystać w dyskusji wyników („popularność wynika z dostępności bibliotek, a nie z dowiedzionej wierności"), ale jako hipotezę autorów, nie fakt.
- Praca nie dostarcza nam metody, metryki ani zbioru danych.

## Cytaty (krótkie, ze stron)

- "Stakeholders using NLP models for decision-making require faithful explanations" (s. 664)

## Pytania i wątpliwości

- Co dokładnie jest w dodatku §B o atrybucjach cech i jak autorzy opisują ich ewaluację? Warto otworzyć pełny PDF z dodatkami.
- Czy tabela udziałów paradygmatów jest wiarygodna dla stwierdzeń typu „LIME/SHAP są popularne poza NLP"? Źródłem jest klasyfikacja LLM na ok. 2 tys. prac, więc raczej jako ilustracja niż twardy dowód.
- W bibliografii pracy są pozycje wartościowe dla nas (do sprawdzenia): Madsen i in. (wersja czasopismowa: ACM Computing Surveys 55(8), 2023, czyli ta sama praca co nasza poprzednia notatka, więc cytować wersję czasopismową), Jacovi i Goldberg 2020 (wierność), Lyu i in. 2022 (przegląd wiernych wyjaśnień), Mosca i in. 2022 (przegląd metod opartych na SHAP w NLP), Luo i in. 2024 (przegląd lokalnych interpretacji), Mosbach i in. 2024, Chefer i in. 2021 (interpretowalność transformerów poza wizualizacją attention), Enguehard 2023 (Sequential IG), Jain i Wallace 2019 (attention), Camburu i in. 2018 (e-SNLI).