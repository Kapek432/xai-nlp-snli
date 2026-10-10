# [Atanasova i in., 2020] A Diagnostic Study of Explainability Techniques for Text Classification

**Link:** https://aclanthology.org/2020.emnlp-main.263 (PDF: https://aclanthology.org/2020.emnlp-main.263.pdf), EMNLP 2020, s. 3256-3274. Kod: https://github.com/copenlu/xai-benchmark (podany w pracy, nie sprawdzałem)  
**Data czytania:** 2026-10-10  
**Status:** przeczytany dokładnie (tekst główny, dodatek A, tabele 2-9). Rysunków (Fig. 1-4, wykresy radarowe właściwości diagnostycznych) nie widziałem, więc o nich wnioskuję tylko z opisu w tekście i z tabel w dodatku.  
**Grupa tematyczna:** ocena wyjaśnień (porównanie metod, metryki)

---

## Problem i teza

Metod wyjaśniania przybywa, ale nie ma wytycznych, którą wybrać dla danego zadania i architektury, a różne metody potrafią dawać sprzeczne wyjaśnienia dla tej samej instancji. Autorzy proponują zestaw pięciu **właściwości diagnostycznych** z automatycznymi miarami i używają go do porównania metod z trzech grup (gradientowe, perturbacyjne, upraszczające) na trzech zadaniach klasyfikacji i trzech architekturach. Główna teza empiryczna: metody gradientowe wypadają najlepiej we wszystkich konfiguracjach, a LIME, Shapley Value Sampling i occlusion są droższe i słabsze na większości właściwości.

## Metoda

Praca nie wprowadza nowej metody wyjaśniania, tylko ramy oceny. Oznaczenia: $\omega^M_{x_i,c}$ to wektor ważności tokenów instancji $x_i$ dla klasy $c$, $w_i \in {0,1}^{|x_i|}$ to złota adnotacja człowieka.

- **Agreement with human rationales (HA):** średnia precyzja (AP) rankingu tokenów względem adnotacji człowieka, liczona dla klasy złotej, uśredniona po zbiorze: $\mathrm{MAP}=\frac{1}{N}\sum_i \mathrm{AP}(w_i,\omega^M_{x_i,y_i})$. Autorzy zastrzegają, że to przybliżenie jakości, a nie dowód, że wyjaśnienie oddaje działanie modelu.
- **Confidence Indication (CI):** czy wyjaśnienie zdradza pewność modelu. Dla instancji liczy się odległość SD między ważnościami dla klasy przewidzianej a ważnościami dla pozostałych klas, regresja logistyczna przewiduje z niej pewność modelu $p_{i,k}$, a miarą jest MAE. Dla dwóch klas odległość to różnica, dla więcej niż dwóch konkatenacja max, min i średniej z różnic. Regresja jest trenowana na 5 podziałach, a ponieważ Transformer jest prawie zawsze bardzo pewny, dodatkowo losowo nadpróbkowuje się instancje o niższej pewności (przedziały co 0,1).
- **Faithfulness (F):** maskowanie 0, 10, ..., 100% tokenów w kolejności malejącej ważności, pole pod krzywą próg-jakość (AUC-TP), porównywane z losową mapą ważności. W Tabeli 6 mniejsza wartość = lepiej (jakość spada szybciej, gdy usuwa się naprawdę ważne tokeny).
- **Rationale Consistency (RC):** czy podobne "ścieżki rozumowania" dają podobne wyjaśnienia. Ścieżkę przybliża odległość aktywacji (uśrednionych po warstwach i neuronach) dwóch modeli tej samej architektury na tej samej instancji, a miarą jest korelacja Spearmana $\rho$ między odległością aktywacji a odległością wyjaśnień. Pary modeli: różne ziarna oraz modele z losową inicjalizacją (bez treningu), żeby mieć pary bliskie i odległe.
- **Dataset Consistency (DC):** ta sama idea, ale dla par instancji w jednym modelu (podobne aktywacje powinny dawać podobne wyjaśnienia). Liczone na 2000 parach o największym nakładaniu słów plus 2000 losowych.
- **Dodatkowo:** koszt obliczeniowy w FLOPs i dwa porównania odniesienia: losowa mapa ważności oraz ta sama miara dla modelu z losową inicjalizacją (MAP RI).

Wyjaśniane metody (6 rodzin, razem 10 wariantów po agregacji): Saliency (gradient), InputXGradient, Guided Backpropagation, Occlusion (baseline zerowy), Shapley Value Sampling (Castro i in. 2009), LIME. Wynik gradientowy dla warstwy embeddingów agreguje się do jednego skalara na token na dwa sposoby: **średnia ($\mu$)** albo **norma $L_2$**.

## Dane i konfiguracja eksperymentów

- **Zbiory z adnotacjami tokenów:** e-SNLI (NLI, 3 klasy; test 9824), Movie Reviews (Zaidan i in. 2007; test 199, średnio ok. 835 tokenów i ok. 56 tokenów rationale), Tweet Sentiment Extraction, TSE (test 2748, średnio ok. 20,5 tokenu i ok. 10 tokenów rationale). Dla Movie Reviews i TSE dzieli się własnych splitów (dev i test z kolejnych podziałów, TSE losowo 80/10/10).
- **Modele (po 5 ziaren):** CNN (GloVe), BiLSTM (GloVe, 3 warstwy liniowe na końcu), Transformer = BERT base uncased z warstwą liniową (Wolf i in. 2019). Strojenie siatką, early stopping.
- **Jakość modeli (macro F1, test, Tabela 2):** e-SNLI: Transformer 0,892, CNN 0,768, LSTM 0,793. Movie Reviews: 0,856 / 0,773 / 0,567. TSE: 0,781 / 0,730 / 0,727. Modele z losową inicjalizacją mają F1 ok. 0,17-0,36.
- **Tabela 3** podaje średnią ze wszystkich właściwości (znormalizowanych do [0,1]) dla każdej pary model-zbiór. W tekście nie widać wzoru agregacji ani tego, jak odwracane są miary typu "mniej = lepiej".

## Wyniki i wnioski

- **Ogólnie:** metody gradientowe z agregacją $L_2$ są zawsze najlepsze lub drugie najlepsze w Tabeli 3. Przykłady (Transformer, e-SNLI): InputXGrad $L_2$ 0,796, Saliency $L_2$ 0,781, LIME 0,809 (najlepszy), losowa mapa 0,201. LIME jest najlepszy w 2 z 9 przypadków (Transformer na e-SNLI, CNN na TSE). Occlusion wypada ogólnie najsłabiej.
- **Agregacja ma duże znaczenie:** warianty $\mu$ InputXGrad i Guided Backprop należą do najgorszych (Transformer, e-SNLI: InputXGrad $\mu$ 0,364, GuidedBP $\mu$ 0,468), a w HA bywają bliskie modelowi z losową inicjalizacją lub gorsze od niego. Autorzy przypuszczają, że uśrednianie wygładza różnice, a norma $L_2$ je wzmacnia.
- **Zgodność z człowiekiem (HA):** najlepszy dla Transformera InputXGrad $L_2$ (MAP 0,624 na e-SNLI, 0,774 na TSE), MAP Transformera jest zawsze wyższy niż CNN i LSTM, co autorzy łączą z jakością modelu. Wyjątek: CNN ma wyższy MAP niż LSTM na e-SNLI mimo niższego F1 (0,768 vs 0,793).
- **Wierność a zgodność z człowiekiem to osobne właściwości:** wysokie F nie oznacza wysokiego HA i odwrotnie. Autorzy wprost zaznaczają, żeby nie mylić zgodności z człowiekiem z wiernością.
- **Faithfulness:** najlepsze są metody gradientowe $L_2$ (np. Transformer e-SNLI ok. 37-38 przy losowej 56,05; CNN ok. 31-34). Warianty $\mu$ i Occlusion/ShapSampl często są bliskie losowej mapie lub gorsze (np. InputXGrad $\mu$ na Transformerze e-SNLI 56,98 > 56,05).
- **Confidence Indication:** najlepsze są ShapSampl, LIME i Occlusion, co autorzy tłumaczą tym, że liczą ważność z różnic pewności modelu na perturbacjach. Różnice są małe (np. Transformer e-SNLI MAE 0,068-0,071 przy losowej 0,087).
- **Rationale Consistency:** brak jednej najlepszej metody. LIME wysoko dla Transformera (0,519 na e-SNLI), $L_2$-gradienty wysoko dla CNN (ok. 0,82 na e-SNLI). Occlusion według autorów najlepszy dla LSTM.
- **Dataset Consistency:** niskie do umiarkowanych korelacje, wyższe dla LIME i gradientów $L_2$; pojawiają się też ujemne (np. CNN na Movie Reviews: ShapSampl $-0,428$).
- **Koszt:** gradienty rzędu $10^3$-$10^5$ FLOPs, a ShapSampl dla Transformera na Movie Reviews rzędu $3 \cdot 10^9$. LIME dla CNN i LSTM na e-SNLI jest tylko ok. 1,5-3 razy droższy od gradientu, więc stwierdzenie "znacznie droższy" jest najmocniejsze dla Transformera i długich tekstów (moje czytanie Tabeli 5).
- **Architektura:** metody wypadają lepiej dla CNN niż dla LSTM i Transformera, co autorzy przypisują prostszej architekturze. To przypuszczenie ("we hypothesize"), niesprawdzone.

## Ograniczenia

- **Brak Integrated Gradients i attention.** IG jest cytowany (Sundararajan i in. 2017), ale nie oceniany. Nie ma też KernelSHAP/partition SHAP: "Shapley Value Sampling" to aproksymacja Castro i in., nie biblioteka SHAP z naszego planu. Wniosek "metody gradientowe są najlepsze" dotyczy Saliency, InputXGrad i GuidedBP, nie IG.
- **Wynik zależy od agregacji.** Najlepsze są warianty $L_2$, które gubią znak (kierunek wpływu), a "średnia" jest podatna na wzajemne znoszenie wartości. Hipoteza (moja, nie autorów): różnica $\mu$ vs $L_2$ dla InputXGrad jest duża, a dla Saliency prawie żadna, co pasuje do tego, że gradient w Saliency jest brany po wartości bezwzględnej, a w InputXGrad ze znakiem. Do sprawdzenia w kodzie.
- **Niejasności w opisie metod:** nie wiadomo z tekstu, jak liczono ważność dla wordpiece'ów BERT-a ani jak ujęto parę zdań w e-SNLI (premise i hypothesis, adnotacje obu), jaki jest "mask token" dla CNN i LSTM w teście wierności, ile próbek użyto w LIME i ShapSampl, ani jak wyliczono FLOPs.
- **Wierność przez maskowanie ma znany problem OOD** (zob. Feng i in. 2018, cytowany przez autorów w innym celu, oraz Hooker i in. 2019 w notatce o Bastings i Filippova). Praca tego nie dyskutuje i nie porównuje z podejściem retrain.
- **Niespójności w tekście i tabelach (do ostrożnego cytowania):**
    - Eq. 4 zapisuje AUC-TP jako pole pod krzywą spadku jakości, a Tabela 6 mówi "mniej = lepiej". Z kontekstu wynika, że to pole pod krzywą jakości, ale zapis wzoru jest niedbały,
    - w Tabeli 6 Transformer e-SNLI ShapSampl ma wartość identyczną z Random (56,05, odchylenie 0,71), co wygląda na pomyłkę przy przepisywaniu,
    - tekst mówi, że Occlusion jest najlepszy dla LSTM we wszystkich zadaniach, a Tabela 8 pokazuje inne najlepsze metody dla e-SNLI (LIME 0,700 vs Occlusion 0,697) i TSE (Saliency $\mu$ 0,667),
    - losowa mapa ma w RC dla CNN na Movie Reviews $\rho = 0,426$, co sugeruje, że miara nie jest czysto "wyjaśnieniowa",
    - ten sam zbiór nazywa się Movie Reviews (Tabela 1) i IMDB (Tabela 3, sekcja 5), a sekcja 4.1 mówi o trzech klasach, co nie pasuje do binarnych recenzji (nie rozstrzygam, co jest poprawne).
- **MAP zależy od gęstości rationale:** na TSE losowa mapa ma MAP 0,573 (ok. połowa tokenów jest oznaczona), więc ta miara słabo rozróżnia metody na tym zbiorze. Na Movie Reviews losowa mapa ma MAP 0,079 (moje wnioskowanie z Tabel 1 i 5).
- **Brak testów istotności:** podane są średnia i odchylenie z 5 ziaren, ale nie ma testów dla różnic między metodami. Różnice w CI są małe w stosunku do odchyleń.
- **Zakres:** tylko klasyfikacja, tylko BERT base, tylko adnotacje na poziomie słów. Autorzy zostawiają annotacje na poziomie zdań na przyszłość.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Najbliższa pracy konfiguracja do naszej:** CNN, LSTM i Transformer, klasyfikacja sentymentu i NLI, metody z trzech grup, wierność przez maskowanie top-k% tokenów, kontrola losowej mapy. Dobry punkt odniesienia do sekcji stanu wiedzy i do porównania wyników. Różnice: oni mają BERT base, my DistilBERT, oni TSE i Movie Reviews, my SST-2, IMDB i SNLI, oni nie mają IG ani attention rollout, my mamy.
- **Agregacja do słowa jest decyzją, która zmienia wyniki.** Praca pokazuje na gradientach, że średnia ze znakiem i norma $L_2$ dają skrajnie różne oceny wierności i HA. U nas dotyczy to IG (Captum zwraca atrybucje per wymiar embeddingu): trzeba zapisać, czy używamy sumy ze znakiem, czy normy, i najlepiej policzyć oba warianty jako analizę wrażliwości. Powiązanie z rozróżnieniem _sensitivity_ vs _saliency_ z notatki o Bastings i Filippova ($L_2$ gradientu to czułość, a nie krańcowy wpływ). Przy sumie ze znakiem ranking jest taki sam jak przy średniej (różnią się stałą $1/d$), więc ostrzeżenie z tej pracy o wariantach $\mu$ może mieć zastosowanie do wariantu "suma", ale to hipoteza do sprawdzenia, nie wynik.
- **Metryka wierności do porównania z ERASER:** krzywa masking 0-100% co 10% w kolejności malejącej ważności jest bliska naszym krzywym top-k%, ale (według tekstu) jest nazwana "sufficiency", choć usuwa się najważniejsze tokeny, co w terminologii ERASER odpowiada raczej comprehensiveness (moja interpretacja, do potwierdzenia z definicjami z ERASER). Warto zapisać w dokumentacji, której definicji używamy, i że maskujemy zdefiniowanym tokenem.
- **Losowa mapa jako baseline:** każda krzywa wierności powinna mieć linię dla losowej mapy ważności, bo praca pokazuje, że niektóre warianty są od niej gorsze.
- **Zgodność z człowiekiem (e-SNLI) a wierność to osobne rzeczy.** Wspiera rozróżnienie _faithful_ vs _plausible_ (notatki o Wiegreffe i Pinter oraz Bastings i Filippova) i uzasadnia, żeby w raporcie nie mieszać obu miar.
- **Stabilność i zgodność:** RC i DC to dwa pomysły na stabilność (między ziarnami i między podobnymi instancjami). W naszej analizie zgodności metod (Kendall $\tau$ z notatki o Jain i Wallace) można je wymienić jako alternatywę, ale RC wymaga wielu wytrenowanych modeli, więc raczej opcjonalnie.
- **Uwaga o SHAP:** ich ShapSampl to inna metoda niż SHAP z naszego planu. Nie cytować wyników tej pracy jako wyników "dla SHAP".
- **Argument do dyskusji:** wynik "gradienty $L_2$ najlepsze, LIME i Shapley sampling gorsze i droższe" jest hipotezą do porównania z naszymi wynikami dla IG, LIME i SHAP. Nie zakładamy, że się powtórzy (inne modele, inny zbiór metod, inna agregacja).
- Metody, modelu ani zbioru stąd nie bierzemy (e-SNLI z adnotacjami do rozważenia osobno, jeśli zdecydujemy się na miary zgodności z człowiekiem).

## Cytaty (krótkie, ze stronami)

- "gradient-based explanations perform best across tasks and model architectures" (abstrakt, s. 3256)
- "should not be confused with estimating the faithfulness of the techniques" (sekcja 5.1, akapit o Faithfulness, s. 3264; zdanie dotyczy HA)

## Pytania i wątpliwości

- Jak dokładnie liczono ważność dla wordpiece'ów BERT-a i dla pary zdań w e-SNLI? Do sprawdzenia w kodzie (github.com/copenlu/xai-benchmark).
- Czy gradient w ich "Saliency" jest brany po wartości bezwzględnej? Od tego zależy interpretacja różnicy $\mu$ vs $L_2$ dla Saliency i InputXGrad.
- Czy wynik "gradienty $L_2$ > LIME > Occlusion" utrzyma się dla IG i DistilBERT, i czy ranking zmieni się przy innym baseline'ie dla IG? Do sprawdzenia w Etapie 2.
- Czy i jak wynik maskowania top-k% zmienia się przy masce [MASK] vs usunięciu tokenu (problem OOD)? Do rozważenia razem z Hooker i in. 2019.
- Jak zmienia się wniosek, jeśli HA liczymy tylko na instancjach, na których model jest poprawny i pewny? Autorzy tego nie rozbijają.
- Do przeczytania: ERASER (DeYoung i in. 2020, definicje comprehensiveness i sufficiency), Jacovi i Goldberg 2020 (jak definiować wierność), Robnik-Sikonja i Bohanec 2018 (źródło spójności i stabilności), Hooker i in. 2019.
- Grupa "ocena wyjaśnień" ma teraz kilka notatek, więc akapit syntezy warto pisać po przeczytaniu ERASER, żeby zestawić jego definicje z tą pracą.