# [Madsen i in., 2022] Evaluating the Faithfulness of Importance Measures in NLP by Recursively Masking Allegedly Important Tokens and Retraining

**Link:** https://arxiv.org/abs/2110.08412 (PDF: https://arxiv.org/pdf/2110.08412), arXiv v3 z 31.10.2022. Konferencja: do potwierdzenia (z pamięci Findings of EMNLP 2022, w pobranym tekście są sekcje Limitations i Impact Statement and Ethics, ale brak nazwy wydarzenia). Kod autorów: github.com/AndreasMadsen/nlp-roar-interpretability  
**Data czytania:** 2026-10-11  
**Status:** przeczytany dokładnie (tekst główny wraz z dodatkami A-G). Rysunków (Fig. 1-10) nie widziałem, więc wnioski o krzywych opieram na tekście i podpisach. Tabele czytałem w postaci tekstowej (Tabela 2 z przedziałami ufności, w Tabeli 8 brakuje części wierszy), więc przypisanie kolumn LSTM i RoBERTa w Tabeli 2 warto potwierdzić w PDF.  
**Grupa tematyczna:** ocena wyjaśnień (metryka wierności) / attention

---

## Problem i teza

Metody ważności tokenów (attention, gradient, Integrated Gradients) mają pokazywać, które słowa model uznał za istotne, ale nie wiadomo, na ile wiernie (faithfulness) odzwierciedlają rzeczywiste rozumowanie modelu. Autorzy odrzucają większość dotychczasowych sposobów sprawdzania tego dla attention (korelacja z innymi miarami, mutowanie attention, uczenie adversarialnego attention) jako nieprzekonujące lub o wąskim zakresie, i proponują metrykę opartą na usuwaniu "rzekomo ważnych" tokenów z douczaniem modelu. Teza: wierność miar ważności zależy zarówno od modelu, jak i od zadania, więc nie ma ogólnej rekomendacji, a sam wynik "attention jest niewierne" z wcześniejszych prac nie jest uniwersalny.

## Metoda

To nowa metryka wierności (nie nowa metoda wyjaśniania), rozwijająca ROAR.

- **ROAR (Hooker i in. 2019, RemOve And Retrain):** usuń top-$k\%$ tokenów uznanych przez miarę za ważne, **wytrenuj model od nowa** na zredukowanym zbiorze (to ma eliminować problem OOD przy usuwaniu), zmierz jakość i porównaj z usuwaniem losowych tokenów. Jeśli miara jest wierna, jakość powinna spaść wyraźnie niżej niż dla losowego usuwania.
- **Adaptacja do NLP:** zamiast usuwać token, zastępuje się go tokenem `[MASK]`, żeby zachować długość sekwencji (długość jest osobnym źródłem informacji niezwiązanym z ważnością). Dla RoBERTa jest to ten sam `[MASK]`, który był używany w pretreningu.
- **Problem redundancji w ROAR:** jeśli dwa tokeny niosą ten sam sygnał, a miara wskaże tylko jeden, drugi zostaje i model nadal działa dobrze. Wtedy wynik ROAR jest niejednoznaczny (miara niewierna albo redundancja w danych).
- **Recursive ROAR:** w każdej iteracji usuwania ważność liczona jest od nowa, a już zamaskowane tokeny pozostają zamaskowane. Wierna miara powinna w następnym kroku wskazać dotąd ukrytą redundancję i ją usunąć. Tekst nie mówi wprost, na którym modelu liczona jest ważność w kolejnych krokach (rozumiem, że na modelu douczonym na danych po poprzednim kroku). Krok to względny odsetek tokenów (10%), a nie pojedynczy token, więc redundancje nie są usuwane w pełni (patrz dodatek F).
- **Interpretacja:** jakość istotnie niższa niż dla losowego usuwania oznacza wierność (w stopniu, a nie absolutnie). Jakość podobna lub wyższa oznacza brak wierności, i to jest wniosek możliwy właśnie dzięki rekurencji. Przy zwykłym ROAR byłby niejednoznaczny.
- **Walidacja syntetyczna (sekcja 3.3):** zadanie z Hooker i in. (16 cech, 4 informacyjne, wzajemnie redundantne), ważność z wag modelu liniowego. Według tekstu Recursive ROAR pokrywa się z prawdą, a ROAR jest gorszy (Fig. 3).
- **Miara skalarna RACU** (relative area-between-curves), niezależna od wielkości kroku:

$$\mathrm{RACU}=\frac{\sum_{i=1}^{I-1}\tfrac{1}{2}\,\Delta x_i\,(\Delta p_i+\Delta p_{i+1})}{\sum_{i=1}^{I-1}\tfrac{1}{2}\,\Delta x_i\,(\Delta b_i+\Delta b_{i+1})},\qquad \Delta x_i=x_{i+1}-x_i,\ \ \Delta p_i=b_i-p_i,\ \ \Delta b_i=b_i-b_I$$

gdzie $p_i$ to jakość dla badanej miary, $b_i$ to jakość dla losowego usuwania, $I$ to liczba kroków (u autorów $r=\{0\%,10\%,\dots,100\%\}$). Wyższe wartości oznaczają większą wierność, wartości zerowe lub ujemne oznaczają wyraźny brak wierności. Licznik to pole między krzywą losową a krzywą miary (pole poniżej losowej liczy się dodatnio, powyżej ujemnie), mianownik to normalizator wynikający z założenia, że jakość z 100% maskowania osiągana jest od razu.

- **Badane miary ważności:**
    - attention (tylko BiLSTM, wagi addytywnego attention),
    - gradient: $\nabla_x f(x)$ po zakodowanym one-hot wejściu, redukcja wymiaru słownika normą $L_2$,
    - input times gradient: $x \odot \nabla_x f(x)$,
    - Integrated Gradients z $k=50$ i baseline'em $b=0$ (zerowy wektor w przestrzeni one-hot):

$$\mathrm{IG}(x)=(x-b)\odot\frac{1}{k}\sum_{i=1}^{k}\nabla_{\tilde x_i} f(\tilde x_i),\qquad \tilde x_i=b+\frac{i}{k}(x-b)$$

- **Ustalenia techniczne:** ważność liczona względem **etykiety prawdziwej** (gold), nie przewidzianej (dodatek A). Nie uwzględnia się tokenów początku i końca sekwencji ani sekwencji pomocniczej w zadaniach parowych, żeby porównanie z attention było uczciwe. Dla RoBERTa autorzy nie oceniają attention, bo nie ma jednej metody zamiany attention z wielu głowic i warstw na ważność tokenów (wspominają Abnar i Zuidema 2020 jako drogie obliczeniowo i wymagające wyboru warstwy, a samą analizę nazywają osobnym tematem badawczym).

## Dane i konfiguracja eksperymentów

- **Zbiory (8, te same co u Jain i Wallace 2019):** SST (binarny, bez neutralnych), IMDB, SNLI (parowy), dwa zadania MIMIC-III na długich notatkach (Diabetes, Anemia), bAbI 1-3 (syntetyczne, parowe).
- **Modele:** BiLSTM z addytywnym attention (konfiguracja identyczna jak u Jain i Wallace) oraz RoBERTa-base dotrenowana standardowo (3 epoki dla nie-bAbI, 8 dla bAbI, AdamW, lr $2\cdot10^{-5}$).
- **Powtórzenia:** 5 ziaren, przedziały ufności 95%.
- **Jakość modeli (Tabela 1, LSTM / RoBERTa, %):** SST 82 / 94, IMDB 90 / 95, SNLI 78 / 91. Średnia długość sekwencji: SST 20, SNLI 16, IMDB 181 (dla LSTM).
- **Kontrola obciążeń (dodatek B.3):** jakość przy 100% maskowania porównana z klasyfikatorem większościowym. Dla SST i IMDB wynik odpowiada większościowemu (długość sekwencji nie niesie informacji), dla SNLI wynosi 67% (LSTM) i 71% (RoBERTa), czyli drugie zdanie samo jest dobrym predyktorem (Gururangan i in. 2018).
- **Koszt (dodatek D):** IG to ok. 2/3 całego czasu obliczeń. Przykład: IMDB, RoBERTa, IG ok. 2 h 10 min wobec ok. 10 min dla gradientu. Obliczenia na V100 (LSTM) i A100 (RoBERTa), więc czasy nie są porównywalne między modelami.

## Wyniki i wnioski

Wybrane wartości RACU (%, wyższe = bardziej wierne, w nawiasie nie podaję przedziałów ufności, które bywają szerokie), zbiory wspólne z naszym planem:

| Zbiór | Miara | LSTM | RoBERTa |
|---|---|---|---|
| SST | Attention | 15,7 | brak |
| SST | Gradient | 7,6 | 26,1 |
| SST | Input times Gradient | 28,0 | 18,6 |
| SST | Integrated Gradients | 37,8 | 32,9 |
| IMDB | Attention | 29,8 | brak |
| IMDB | Gradient | 3,1 | 25,4 |
| IMDB | Input times Gradient | 28,4 | 16,9 |
| IMDB | Integrated Gradients | 32,5 | 35,1 |
| SNLI | Attention | 36,5 | brak |
| SNLI | Gradient | 18,7 | 50,7 |
| SNLI | Input times Gradient | -10,7 | 41,0 |
| SNLI | Integrated Gradients | -13,9 | 56,7 |

- **Wierność zależy od modelu.** Najwyraźniej widać to na SNLI (dla LSTM input times gradient i IG mają ujemne RACU, dla RoBERTa IG jest najlepsze z wartością 56,7). Podobnie gradient na IMDB (3,1 vs 25,4).
- **Wierność zależy od zadania.** Dla LSTM attention jest najlepsze na SNLI, a input times gradient i IG na SST. Dla RoBERTa IG jest najlepsze na IMDB i SNLI, a gradient na bAbI-1 i bAbI-2 (IG jest tam najgorsze we wszystkich bAbI).
- **Attention bywa wierne.** Dla LSTM attention jest w czołówce na większości zbiorów, wyjątkiem jest SST. Autorzy piszą, że to przeczy wnioskom wcześniejszych prac o niewierności attention. Różnica może wynikać z innej definicji wierności i metryki (moja interpretacja, ważna przy cytowaniu).
- **IG nie musi być lepszy od prostszych metod gradientowych.** Na bAbI-2, bAbI-3 (oba modele) i SNLI (LSTM) co najmniej jedna miara gradientowa jest istotnie bardziej wierna niż IG, a IG kosztuje ok. 50 razy więcej obliczeń niż gradient. Autorzy uważają to za rzadko opłacalny kompromis.
- **Miary najlepiej rankingują górne tokeny.** Największy spadek jakości następuje zwykle przy 10-20% zamaskowanych tokenów, potem rankingi są zaszumione (szczególnie bAbI i Diabetes dla LSTM).
- **Class leakage.** Ponieważ ważność liczona jest względem etykiety prawdziwej, zamaskowanie "ważnych" tokenów może zdradzać etykietę i jakość potrafi wzrosnąć (najwyraźniej bAbI-3 z RoBERTa przy ok. 60% maskowania). Efekt występuje także w zwykłym ROAR i prawdopodobnie we wszystkich metrykach wierności, ale może tylko zaniżyć, nie zawyżyć, wierność (dodatek A).
- **Rzadkość (sparsity).** We wstępie autorzy piszą, że attention daje zwykle rzadsze wyjaśnienia niż gradient i IG, ale dodatek E jest ostrożniejszy: attention jest najrzadsze głównie na bAbI, poza tym najrzadszy bywa IG, a różnice często są zbyt małe, by miały znaczenie praktyczne. Wstęp jest więc mocniejszy niż dodatek.
- **Zwykły ROAR vs Recursive ROAR (dodatek G):** na Diabetes dopiero Recursive ROAR pokazuje gradient i input times gradient jako wierne (a dla RoBERTa także IG), co potwierdza wpływ redundancji.
- **Krok jednego tokenu (dodatek F):** przybliżenie krokiem 10% wpływa na wartości (np. dla Diabetes z RoBERTa i IG: 65% przy 10% maskowania, czyli ok. 51 tokenów, wobec 55% przy 10 tokenach), ale wnioski pozostają takie same.

## Ograniczenia

- **Koszt i wymóg retrenowania (autorzy):** ocenia się wierność **architektury w zadaniu**, a nie konkretnej instancji modelu. Metryka jest wykonalna tylko tam, gdzie da się wielokrotnie trenować model i policzyć miarę dla całego zbioru, więc nie nadaje się np. do SHAP z wykładniczym kosztem ani do dużych modeli.
- **Obciążenia danych (autorzy):** jeśli zbiór jest silnie obciążony (np. sama długość sekwencji przewiduje klasę), jakość przy 100% maskowania pozostaje wysoka i nic nie można powiedzieć o wierności. Dla SNLI problem występuje, bo hipoteza sama jest dobrym predyktorem.
- **Class leakage (autorzy):** może sztucznie zaniżać wierność.
- **Tylko wierność:** brak ewaluacji przez ludzi (human-groundedness) i w docelowym zastosowaniu. Autorzy sami zaznaczają, że sama wierność nie wystarcza.
- **Zakres:** tylko klasyfikacja, 4 miary, BiLSTM i RoBERTa-base. **Brak oceny attention w RoBERTa** (ani rollout, ani innych agregacji). Brak LIME, SHAP, occlusion. Wniosków dla attention **nie wolno przenosić** na transformery.
- **Metryka kosztem dokładności:** krok 10% to przybliżenie, redundancje nie są usuwane w pełni.
- **Przedziały ufności bywają szerokie** (np. IG na bAbI-3 z RoBERTa: -27,9 z przedziałem od ok. -77 do -10, Anemia: attention LSTM 7,6, przedział od ok. 0,8 do 15,5), więc część różnic między miarami jest statystycznie niepewna.- **Krytyka innych metod w related work (część z nich to opinia autorów):** korelacja z innymi miarami nie mówi o wierności, bo miary odniesienia same nie muszą być wierne (zgodnie z uwagą w naszej notatce o Jain i Wallace). Mutowanie attention jest OOD (Wiegreffe i Pinter 2019). Adversarial attention zmienia przedmiot badania (model, nie standardowe attention). Zadania syntetyczne (Arras i in. 2022) nie przenoszą się na dane rzeczywiste. Metoda Bastings i in. 2021 (wstrzykiwanie sztucznych korelacji) autorzy uważają za najbardziej zasadną z alternatyw, ale ograniczoną do wykrywania znanych korelacji.
- Autorzy nie omawiają Serrano i Smith 2019 (pracy nie widać w ich bibliografii), więc nie wiem, jak oceniliby ich test usuwania.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Tło i uzasadnienie braku "jednej najlepszej metody":** praca wprost mówi, że ranking miar zależy od modelu i zadania. To uzasadnia, dlaczego porównujemy wiele metod (IG, LIME, SHAP, rollout) na obu zadaniach, a nie wybieramy jednej z góry. Do zdania w stanie wiedzy obok Bastings i Filippova (które z kolei krytykują samo użycie attention).
- **Zastrzeżenie przy cytowaniu:** wnioski dotyczą BiLSTM i RoBERTa-base z usuwaniem tokenów, retrenowaniem i etykietą prawdziwą. Nasz DistilBERT z ERASER (bez retrenowania) to inna konfiguracja. Wolno wnioskować "wynik zależy od modelu i zadania", ale nie "IG jest/nie jest wierniejszy" dla naszych modeli.
- **Luka, którą wypełniamy:** autorzy świadomie nie oceniają attention w transformerze. Nasz rollout dla DistilBERT dotyka dokładnie tego miejsca (hipoteza: ich wniosek "attention bywa wierne" dotyczy attention LSTM i nie rozstrzyga o rollout).
- **ERASER bez retrenowania a Hooker i in.:** Madsen i in. wskazują, że usuwanie bez retrenowania ma problem OOD (to samo co w notatce Bastings i Filippova). Nasze metryki (comprehensiveness i sufficiency) go nie rozwiązują, więc w ograniczeniach metryk trzeba to zapisać. Pełne ROAR jest dla nas zbyt drogie (retrenowanie dla każdego kroku i metody, 5 ziaren). Ewentualna wersja okrojona (kilka wartości $k$, jedno ziarno) to opcja do rozważenia, raczej poza zakresem.
- **Zgodność z naszymi krzywymi top-k%:** wniosek, że miary najlepiej rankingują górne 10-20% tokenów, wspiera pomysł patrzenia na krzywe w funkcji $k$, a nie na jedną wartość (por. uwaga w notatkach o Samek i in. oraz Jain i Wallace o top-k). Spodziewany zakres istotnych różnic w naszych wynikach to małe $k$ (hipoteza do sprawdzenia).
- **Etykieta, względem której liczymy ważność:** autorzy podkreślają, że liczą ją względem etykiety prawdziwej i że rzadko się to dokumentuje (przypis 2: nie znaleźli tego opisu dla innych metryk). U nas trzeba zdecydować i zapisać, czy ważność i comprehensiveness/sufficiency liczymy dla klasy przewidzianej czy prawdziwej. Z notatek nie wynika, co przyjęliśmy.
- **Baseline IG:** praca używa $b=0$ w przestrzeni one-hot (przy mnożeniu przez embeddingi to w praktyce zerowy embedding, moja interpretacja), nie `[PAD]` ani `[MASK]`. Wyniki nie przenoszą się więc na Captum z embeddingami DistilBERT, gdzie wybór baseline'u (Enguehard) ma duże znaczenie. Przy porównywaniu z naszymi wynikami trzeba o tym pamiętać.
- **Maskowanie w metryce a metoda:** w pracy to samo `[MASK]` służy do maskowania w metryce, a baseline IG jest inny. U nas, jeśli IG dostaje baseline `[MASK]` i metryka też zastępuje `[MASK]`, to powstaje ryzyko "zgrania" metody z metryką (por. notatka o Enguehard).
- **Koszt IG:** autorzy twierdzą, że IG jest ok. 50 razy droższy od gradientu i rzadko wart tego kosztu. To argument, by w analizie dodać **zwykły gradient** (lub input times gradient) jako tani punkt odniesienia obok IG (do rozważenia, nie decyzja). Wniosek z pracy dotyczy ich konfiguracji, więc u nas może wyjść inaczej.
- **Zbiory:** SST, IMDB i SNLI są też w tej pracy, ale z RoBERTa-base i BiLSTM, nie z DistilBERT. Wyniki z Tabeli 2 można traktować jako punkt odniesienia jakościowego (kolejność metod), nie liczbowego. Dla SNLI kontrola obciążeń (hipoteza daje 67-71% przy 100% maskowania) przypomina, że w NLI jest problem artefaktów w hipotezie, co ma znaczenie dla interpretacji naszych krzywych dla NLI.
- **Class leakage:** efekt, że usuwanie "ważnych" słów może zdradzać etykietę, jest też możliwy w naszej ewaluacji z `[MASK]` (zwłaszcza dla SST-2 przy słowach silnie związanych z klasą). Do odnotowania w ograniczeniach (hipoteza, nie zmierzone).
- **Powiązanie z wcześniejszymi notatkami:**
    - Jain i Wallace, Serrano i Smith: Madsen i in. piszą, że ich wynik przeczy wnioskom tych prac, ale jednocześnie kwestionują metodologię części z nich (korelacja, mutacja attention) i używają innej metryki wierności (moja interpretacja: to nie jest bezpośrednie obalenie ich wyników). Różnica wniosków ("attention niewierne" vs "attention bywa wierne") wynika więc w dużej mierze z różnicy w metryce (to dobry materiał do akapitu syntezy),
    - Wiegreffe i Pinter 2019 są tu streszczone tylko pośrednio (jako krytyka mutowania attention jako OOD), więc nadal warto przeczytać oryginał,
    - Bastings i in. 2021 ("Will You Find These Shortcuts?") to prawdopodobnie inna praca niż Bastings i Filippova (2020) z naszej notatki, do sprawdzenia i ewentualnie osobna notatka.

## Cytaty (krótkie, ze stronami)

- "both model-dependent and task-dependent" (abstrakt, s. 1; numer strony do potwierdzenia z PDF)
- "no general recommendation can be made for NLP practitioners" (sekcja 7, s. do uzupełnienia z PDF)

## Pytania i wątpliwości

- Czy kolejność metod z Tabeli 2 (np. IG najlepsze dla RoBERTa na SNLI i IMDB) powtórzy się dla DistilBERT i naszych dotrenowanych modeli, i czy zależy od baseline'u IG? Do zmierzenia w Etapie 2.
- Czy RACU lub analogiczne pole między krzywą metody a krzywą losową (na naszych krzywych comprehensiveness) da sensowną miarę skalarną do porównania metod? To adaptacja poza pracą (u autorów chodzi o jakość po retrenowaniu), więc trzeba ją opisać jako własną.
- Na którym modelu liczona jest ważność w kolejnych iteracjach Recursive ROAR (douczonym czy początkowym)? Do sprawdzenia w kodzie autorów.
- Czy ważność względem etykiety prawdziwej vs przewidzianej zmienia nasze wyniki (zwłaszcza dla przykładów błędnie sklasyfikowanych)?
- Do przeczytania: Hooker i in. 2019 (ROAR, źródło metody), Wiegreffe i Pinter 2019, Bastings i in. 2021, Jacovi i Goldberg 2020 (definicja wierności), Meister i in. 2021 (Is Sparse Attention more Interpretable?).
- Zweryfikować: konferencja (Findings of EMNLP 2022?), numery stron cytatów, przypisanie kolumn w Tabeli 2, brakujące wiersze Tabeli 8.
