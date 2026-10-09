# [Wiegreffe i Pinter, 2019] Attention is not not Explanation

**Link:** https://arxiv.org/abs/1908.04626 (PDF: https://arxiv.org/pdf/1908.04626v2), EMNLP 2019 (informacja z pamięci, w pobranym tekście brak danych o konferencji, do potwierdzenia)  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (tekst główny wraz z dodatkami A-C). Rysunków (Fig. 1-6) nie widziałem, więc wnioski o nich opieram na opisie i podpisach. W Fig. 2 (przykład z IMDb) w pobranym tekście są tylko słowa, bez wartości wag.  
**Grupa tematyczna:** attention / ocena wyjaśnień (odpowiedź na Jain i Wallace 2019)

---

## Problem i teza

Odpowiedź na pracę Jain i Wallace „Attention is not Explanation". Autorzy zgadzają się, że pytanie jest ważne i że eksperymenty z korelacją attention z gradientami i LOO są przekonujące, ale uważają, że eksperymenty **kontrfaktyczne** (permutacje i „adversarial attention") nie dowodzą tezy J&W. Argumenty: (1) rozkład attention nie jest „prymitywem", bo jest liczony przez moduł trenowany razem z resztą modelu, więc odcięcie go od parametrów usuwa to, co uzasadnia sens wyjaśnienia, (2) istnienie alternatywnego wyjaśnienia nie oznacza, że oryginalne jest fałszywe („attention jako _jedno_ wyjaśnienie, nie _jedyne_"), (3) wniosek zależy od definicji wyjaśnienia (wiarygodne dla człowieka vs wierne modelowi). Proponują cztery testy zastępcze i wnioskują, że w badanych zadaniach nauczone attention w LSTM niesie coś sensownego o relacji token-predykcja, choć adversarial rozkłady da się znaleźć w niektórych zadaniach.

## Metoda

Ta sama architektura co J&W (jednowarstwowy BiLSTM + addytywne attention, te same hiperparametry, zreprodukowane wyniki), analiza na zbiorach testowych, miary F1 klasy pozytywnej, TVD (zmiana predykcji) i JSD (zmiana rozkładu attention). Cztery testy:

- **Uniform (3.2):** attention zamrożone do rozkładu jednostajnego. Jeśli wynik prawie się nie pogarsza, attention nie jest potrzebne i zadanie nie nadaje się do tej dyskusji.
- **Wariancja między ziarnami (3.3):** 8 modeli z różnymi ziarnami inicjalizacji jako punkt odniesienia, ile zmienności attention jest „normalne". Wynik porównywany z adversarial J&W na tej samej płaszczyźnie (max JSD vs max attention).
- **Diagnostyczny MLP (3.4):** model bezkontekstowy (token-level warstwa afiniczna + tanh, bez dostępu do sąsiednich słów), którego wyjście jest ważone **narzuconym** per-instancyjnym rozkładem. Wagi prowadzące: Uniform, Trained MLP (uczy się sam, jak „average" u J&W), Base LSTM (attention z wytrenowanego LSTM) i Adversary. Idea: jeśli attention niesie rzeczywiście użyteczną informację o ważności tokenów, powinno pomagać prostemu modelowi, a alternatywne rozkłady powinny pomagać tak samo.
- **Adversarial spójny z modelem (4):** zamiast szukać wag osobno dla każdej instancji, trenuje się cały model adversarial M_a, ze stratą TVD(ŷ_a, ŷ_b) − λ·KL(α_a ‖ α_b) względem modelu bazowego M_b. λ reguluje kompromis między zgodnością predykcji a odległością attention. Kształt krzywej TVD vs JSD: wypukły wspiera tezę J&W (JSD łatwo manipulować), wklęsły ją osłabia.

## Dane i konfiguracja eksperymentów

- Tylko **klasyfikacja binarna**, angielski, te same wersje i podziały co J&W: SST, IMDb, 20 Newsgroups (hokej vs baseball), AG News (World vs Business), Diabetes i Anemia (MIMIC-III). Zbiór ADR pominięty, bo nie wszystkie tweety są dostępne. QA i NLI poza zakresem (autorzy wymieniają je jako przyszłą pracę).
- Jeden model, BiLSTM z attention (nie rozważają CNN ani transformerów). W SST modele trenowane 80 epok (reszta 40), a najlepsza epoka wybierana wg straty **na zbiorze testowym** (podpis Tabeli 5).

## Wyniki i wnioski

- **Uniform (Tabela 2, F1 attention zreprodukowane vs uniform):** Diabetes 0,775 vs 0,706, Anemia 0,938 vs 0,899, IMDb 0,902 vs 0,879, SST 0,831 vs 0,822, AG News 0,964 vs 0,960, 20News 0,942 vs 0,934. Dla AG News i 20News (a częściowo SST) attention prawie nic nie wnosi. Autorzy wykluczają dwa zbiory newsowe, SST uznają za graniczny, ale zostawiają.
- **Ziarna:** dla SST rozkłady attention są zaskakująco stabilne między ziarnami. Dla klasy negatywnej w Diabetes zmiany z samych ziaren są już duże, więc adversarial J&W wygląda tam mniej imponująco.
- **Diagnostyczny MLP (Tabela 3, F1: Diabetes / Anemia / SST / IMDb):** Uniform 0,404 / 0,873 / 0,812 / 0,863, Trained MLP 0,699 / 0,920 / 0,817 / 0,888, **Base LSTM 0,753 / 0,931 / 0,824 / 0,905**, Adversary (λ = 0,001) 0,503 / 0,932 / 0,592 / 0,700. Wagi z LSTM pomagają bezkontekstowemu modelowi bardziej niż jego własne i niż jednostajne. Wyjątkiem jest Anemia, gdzie adversary też wypada dobrze (autorzy tłumaczą to skośnym rozkładem klas i kilkoma tokenami wskazującymi klasę pozytywną).
- **Adversarial spójny:** model adversarial odtwarza predykcje (TVD ok. 0,014-0,036, F1 zbliżone do bazowego), a średnie JSD przekracza 0,4. Przykłady: Diabetes λ = 2e-4: JSD 0,409; SST λ = 5,25e-4: 0,514; IMDb λ = 8e-4: 0,405. Krzywe TVD-JSD są w większości **wypukłe**, co wspiera tezę o podatności attention na manipulację, ale adversary J&W (per-instancyjny) leży wyraźnie poniżej krzywych spójnego modelu, co autorzy interpretują jako znaczne przeszacowanie efektu. SST jest outlierem (JSD można zwiększać prawie bez kosztu, a uniform leży pod krzywą). Klasa pozytywna w Diabetes daje krzywą bliską wklęsłej.
- **Wniosek:** attention w LSTM nie jest dowolne (nie da się go łatwo „zhakować" bez utraty użyteczności), ale adversarial rozkłady dają się znaleźć w części zadań, więc nie wolno traktować go jako _jedynej, wiernej_ interpretacji. Jak piszą sami: „attention is not explanation if you don't need it" (sekcja 3.2).
- **Definicje (sekcja 5):** za Lipton, Rudin i Riedl rozróżniają przejrzystość/interpretowalność (zrozumienie, co model robi) i wyjaśnialność (wiarygodna, niekoniecznie wierna rekonstrukcja). Przy definicji „plausible" argument J&W o wyłączności nie jest rozstrzygający i potrzebna jest ocena przez ludzi. Przy definicji „faithful/responsibility" kontrfaktyczny pomysł J&W ma wartość, a autorzy sami uznają, że pytanie, czy wysokie attention powoduje predykcję, jest w pracach dotąd w dużej mierze nierozstrzygnięte.

## Ograniczenia

- **Tylko BiLSTM + addytywne attention, tylko klasyfikacja binarna, tylko angielski.** Brak NLI, QA, transformerów i attention wielogłowicowego. Wniosków nie należy przenosić na DistilBERT.
- **Brak oceny przez ludzi** (autorzy wymieniają ją jako kierunek dalszych prac), mimo że część argumentu dotyczy „plausibility".
- **Diagnostyczny MLP mierzy użyteczność** attention jako wag prowadzących dla prostego modelu, a nie to, z czego korzystał oryginalny model. Autorzy nazywają to ewaluacją „functionally-grounded" na zadaniach zastępczych. Dowodzi, że attention niesie informację o tokenach, a nie że model decyduje _z powodu_ tych tokenów (to moja uwaga, w duchu ich własnych zastrzeżeń).
- **Pojedynczy model adversarial na λ**, a progi (np. średnie JSD > 0,4) wybrane przez autorów. Wielu różnych adversarialnych modeli naraz nie badają (zapowiedź przyszłej pracy). Brak testów istotności, a ziarna (8) użyte tylko w analizie wariancji attention.
- **Epoka dla SST wybierana na zbiorze testowym** (podpis Tabeli 5), co może lekko zawyżać wyniki. Wpływ prawdopodobnie niewielki, ale to niepoprawna procedura, jeśli ktoś chciałby odtwarzać wyniki.
- Autorzy sami zaznaczają, że część zbiorów (AG News, 20News, częściowo SST) nie nadaje się do testowania tezy, więc wnioski opierają się właściwie na Diabetes, Anemia i IMDb.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Definicje wyjaśnienia do sekcji „cel i zakres":** rozróżnienie _plausible_ vs _faithful_ dobrze porządkuje nasz plan. Rdzeniem jest wierność (comprehensiveness i sufficiency z ERASER), a opcjonalna zgodność z e-SNLI to miara wiarygodności dla człowieka (plausibility). Warto to wprost zapisać w dokumentacji, a wniosek „wyjaśnienie A jest lepsze od B" formułować osobno dla każdej z tych osi.
- **Kontrola punktu odniesienia i zmienności:** praca podkreśla, że bez punktu odniesienia (uniform, wariancja między ziarnami) nie wiadomo, czy wynik jest duży. To zgodne z naszym planem (losowe ważności jako baseline, kilka ziaren dla LIME/SHAP, opcjonalna stabilność). Zmienność między ziarnami warto raportować razem z wynikami, a nie tylko pojedyncze liczby.
- **Argument do dyskusji o attention:** razem z J&W daje dwie strony sporu. W notatce o Abnar i Zuidema wskazano brak ewaluacji wierności i słabą korelację na DistilBERT/SST-2. Wnioski W&P (attention bywa sensowne, ale nie jedyne) przemawiają za ostrożną interpretacją rollout, nie za jego odrzuceniem. Do porównania z naszymi krzywymi comprehensiveness/sufficiency: jeśli rollout wypadnie słabo, nie wolno tego przenosić na attention w ogóle, a jeśli dobrze, trzeba sprawdzić, co to mówi o wierności, a co tylko o użyteczności.
- **Pomysł do rozważenia (nie decyzja):** idea „wagi prowadzące dla prostego modelu" (3.4) jest w pewnym sensie metryką użyteczności atrybucji niezależną od oryginalnego modelu. W naszym zakresie nie robimy tego, ale to możliwy punkt do wspomnienia jako uzupełnienie metryk ERASER.
- **Ograniczenia zastosowania:** praca dotyczy LSTM z attention. Nasz LSTM/CNN nie ma w planie attention, a transformer ma self-attention, więc to dla nas przede wszystkim źródło koncepcji i metodologii, a nie wyników do przeniesienia.
- **Zbiory:** SST i IMDb są wspólne z naszym planem. Wynik, że SST jest „graniczny" (uniform prawie tak dobry jak attention), jest ciekawą uwagą o zadaniu, ale dotyczy LSTM, a nie DistilBERT.

## Zalążek akapitu syntezy (grupa attention, szablon z Szablonu notatki; do przeredagowania po kolejnych pracach)

> [Jain i Wallace, 2019] twierdzą, że wagi attention w BiLSTM słabo korelują z gradientami i LOO oraz że da się znaleźć alternatywne rozkłady dające tę samą predykcję, więc nie powinny być traktowane jako wyjaśnienie. [Wiegreffe i Pinter, 2019] pokazują jednak, że przy spójnym z modelem treningu adversarial efekt jest znacznie mniejszy niż w wersji per-instancyjnej, a wagi z wytrenowanego LSTM pomagają prostemu modelowi bezkontekstowemu bardziej niż rozkłady adversarial, więc attention niesie realną informację o ważności tokenów. [Abnar i Zuidema, 2020] dla transformera pokazują z kolei, że surowe attention w wyższych warstwach słabo odpowiada ważności tokenów wejściowych, a rollout i flow są lepsze, choć dla DistilBERT/SST-2 różnice są małe. Różnica wynika z definicji wyjaśnienia (wierność modelowi vs wiarygodność), z architektury (BiLSTM vs transformer) oraz z miary odniesienia (korelacja z innymi atrybucjami vs ocena wierności). W naszym projekcie oznacza to, że attention rollout traktujemy jako jedną z metod do oceny przez comprehensiveness i sufficiency, a nie jako wyjaśnienie z założenia, i że wnioski z prac o LSTM nie przenoszą się automatycznie na transformer.

## Cytaty (krótkie, ze stronami)

- "attention is not explanation if you don't need it" (sekcja 3.2; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Czy dla self-attention w transformerach zachodzi coś analogicznego (wagi attention niosą informację, ale nie są wyłączne)? Praca tego nie bada. Do sprawdzenia w literaturze i na naszych krzywych dla rollout.
- Jak w naszym projekcie rozstrzygnąć, czy wierność i wiarygodność dla człowieka (e-SNLI) dają zgodne rankingi metod? To pytanie badawcze, jeśli starczy czasu na opcjonalną zgodność z e-SNLI.
- Jak raportować zmienność metod między ziarnami i uruchomieniami, żeby spełnić postulat „punktu odniesienia"? Do decyzji w Etapie 3.
- Do przeczytania: Serrano i Smith 2019 („Is attention interpretable?"), wspomniana w tej pracy, oraz Brunner i in. 2020 i Chefer i in. 2021 (z poprzednich notatek). Po jednej z nich grupa „attention" będzie mieć podstawę do pełnej syntezy.
- Zweryfikować: dane konferencji (EMNLP 2019), numer strony cytatu. W&P powołują się na wersję v3 pracy J&W (post-konferencyjną). Ta sama wersja jest użyta w naszej notatce o J&W.