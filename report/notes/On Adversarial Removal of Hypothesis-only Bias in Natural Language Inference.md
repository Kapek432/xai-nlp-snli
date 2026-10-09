# [Belinkov i in., 2019] On Adversarial Removal of Hypothesis-only Bias in Natural Language Inference

**Link:** https://aclanthology.org/S19-1028/ (PDF: https://aclanthology.org/S19-1028.pdf), *SEM 2019, s. 256-262 (dane z nagłówka pobranego tekstu)  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (cały tekst, bibliografia i dodatek A). Rysunków (Fig. 1-3) nie widziałem, więc wnioski o nich opieram na opisie w tekście. Autorzy: Belinkov, Poliak, Shieber, Van Durme, Rush.  
**Grupa tematyczna:** dane / model (artefakty w SNLI)

---

## Problem i teza

W popularnych zbiorach NLI, w szczególności w SNLI, same hipotezy zawierają sygnał o etykiecie, więc model może osiągać wysoką trafność, ignorując przesłankę. Autorzy sprawdzają, czy uczenie adversarialne pozwala nauczyć się reprezentacji hipotezy wolnych od tego obciążenia przy niewielkim koszcie trafności. Wniosek jest ostrożny: reprezentacje mogą być "mniej obciążone", ale zależy to od techniki, a sama usunięta trafność nie dowodzi, że obciążenie zniknęło.

## Metoda

Architektura bazowa to InferSent: osobne enkodery przesłanki $g_P$ i hipotezy $g_H$ (BiLSTM z max-poolingiem, GloVe), a klasyfikator łączy wektory $p$ i $h$ przez konkatenację, różnicę i iloczyn element po elemencie. Standardowa strata:

$$\mathcal{L}_{NLI} = \mathcal{L}\big(c_{NLI}([g_P(P); g_H(H)]),, y\big)$$

Dwie metody adversarialne, obie z warstwą odwracającą gradient (GRL, Ganin i Lempitsky) skalowaną przez $\lambda_{Enc}$:

- **AdvCls:** dodatkowy klasyfikator $c_{Hypoth}$ przewiduje etykietę NLI wyłącznie z $h$, a gradient odwrócony trafia do $g_H$:

$$\mathcal{L} = \mathcal{L}_{NLI} + \lambda_{Loss},\mathcal{L}_{Adv}$$

- **AdvDat:** dla ułamka $\lambda_{Rand} \in [0,1]$ przykładów przesłanka jest podmieniana na losową z innego przykładu. Dla nich gradient przez $g_P$ jest blokowany (GRL$_0$), a przez $g_H$ odwracany:

$$\mathcal{L} = (1-\lambda_{Rand}),\mathcal{L}_{NLI} + \lambda_{Rand},\mathcal{L}_{RandAdv}$$

Metoda zakłada, że etykieta pary $(P, H)$ powinna różnić się od etykiety $(P', H)$, co autorzy przyznają, że nie zawsze zachodzi (przypis 1, np. dla klasy neutralnej).

## Dane i konfiguracja eksperymentów

- **Zbiór:** tylko SNLI (standardowy podział), dodatkowo SNLI-hard (Gururangan i in. 2018, podzbiór odfiltrowany z artefaktów). Uzasadnienie: według Poliak i in. 2018 model tylko-hipoteza ma tu ok. 69% przy bazie ok. 34%, czyli SNLI ma największe obciążenie spośród 10 zbiorów NLI.
- **Model:** InferSent z domyślnymi hiperparametrami z jego repozytorium (SGD, lr 0,1, zanik 0,99, dzielenie lr przez 5 przy spadku trafności na walidacji, maks. 20 epok). Embeddingi GloVe **nie były aktualizowane**.
- **Przeszukiwanie:** $\lambda_{Loss}, \lambda_{Rand}, \lambda_{Enc} \in {0{,}05;,0{,}1;,0{,}2;,0{,}4;,0{,}8;,1{,}0}$, a w dodatku A dla AdvCls do 5. Do tabeli wybrano konfiguracje najlepsze na walidacji.
- **Analizy:** (1) ponowne trenowanie klasyfikatora tylko-hipoteza na zamrożonym enkoderze hipotezy (miara "ukrytego" obciążenia), (2) wpływ siły parametrów adversarialnych, (3) dla 10 słów-wskaźników (np. _sleeping_, _nobody_) prawdopodobieństwo przewidzenia sprzeczności przy ich obecności w hipotezie.

## Wyniki i wnioski

Trafność (%) z Tabeli 2:

|Model|Val|Test|Hard|
|---|---|---|---|
|Baseline (InferSent)|84,25|84,22|68,02|
|AdvCls|84,58|83,56|66,27|
|AdvDat|78,45|78,30|55,60|

- **AdvCls** kosztuje mało (test -0,66 pkt, hard -1,75 pkt) i jest stabilny względem hiperparametrów. **AdvDat** traci na teście ok. 5,9 pkt, a na SNLI-hard ok. 12,4 pkt, i jest bardzo wrażliwy na duże wartości $\lambda_{Rand}$ i $\lambda_{Enc}$ (Fig. 2).
- **Ukryte obciążenie:** po zamrożeniu enkodera klasyfikator tylko-hipoteza uczony od nowa wraca do poziomu zbliżonego do pełnego modelu tylko-hipoteza, czyli AdvCls **nie usuwa** obciążenia z reprezentacji (zgodnie z Elazar i Goldberg 2018 dla atrybutów demograficznych). Dla AdvDat obciążenie maleje wraz ze wzrostem parametrów, nawet poniżej poziomu losowego enkodera, ale kosztem trafności NLI.
- **Losowy zamrożony enkoder** daje 63,26% przy większości 34,28%, więc sam GloVe niesie dużo informacji o etykiecie. Autorzy sugerują, że przyszłe próby adversarialne powinny obejmować także embeddingi.
- **Słowa-wskaźniki (Tab. 3):** korelacje modelu bazowego z predykcją sprzeczności są bardziej jednolite niż empiryczne $\hat{p}(l\mid w)$, więc słowa-wskaźniki nie muszą silnie wpływać na model. AdvDat z (0,4; 1) wyraźnie zmniejsza odsetek predykcji sprzeczności dla tych słów, ale inne konfiguracje tego nie robią (efekt silnie zależy od hiperparametrów).

## Ograniczenia

- **Jedna architektura i jeden zbiór** (InferSent na SNLI). Brak transformerów i brak innych zbiorów NLI.
- **Brak informacji o ziarnach losowych i testach istotności** w tekście. Wyniki to prawdopodobnie pojedyncze uruchomienia (do potwierdzenia, tekst o tym milczy).
- **Wybór konfiguracji na walidacji** i pokazanie dla Tabeli 3 tylko 10 najbardziej obciążonych słów. Kolumny w wersji tekstowej są zniekształcone, więc interpretację wartości ujemnych ("percentage decrease" ujemne oznacza wzrost predykcji sprzeczności) wnioskuję z kontekstu.
- **Alternatywne wyjaśnienie spadku na SNLI-hard** (przypis 4, uwaga recenzenta): spadek może wynikać z ogólnej utraty informacji w reprezentacji hipotezy, a nie z usuwania obciążenia. Autorzy uważają, że Sekcja 4.3 sugeruje, że utrata jest bardziej skupiona na obciążeniu, ale nie jest to dowód.
- **Metoda AdvDat** zakłada różne etykiety dla $(P,H)$ i $(P',H)$, co dla klasy neutralnej może nie zachodzić.
- Praca **nie dotyczy wyjaśnialności**: nie mierzy żadnych atrybucji ani wierności.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [x] bierzemy zbiór danych / model (kontekst dla SNLI)
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Sekcja o danych i ograniczeniach:** praca daje cytowalne uzasadnienie, że SNLI ma artefakty hipotezy, więc wyjaśnienia dla NLI mogą odzwierciedlać nie rozumowanie o relacji, tylko skróty. To warto zapisać jako zastrzeżenie przy interpretacji wyników na SNLI.
- **Decyzja metodologiczna o perturbacjach w parze zdań (Etap 2):** plan wymaga zdecydowania, czy perturbujemy obie części, czy tylko hipotezę. Ta praca jest argumentem, że sama hipoteza niesie znaczną część sygnału, więc wybór ma konsekwencje dla interpretacji. Do zapisania razem z uzasadnieniem. Nie rozstrzyga, którą opcję wybrać.
- **Hipoteza do sprawdzenia (nie wynik):** jeśli nasze modele nauczyły się skrótu, to udział sumy ważności przypadający na tokeny hipotezy powinien być wysoki. Prosty wskaźnik: stosunek sumy $|a_i|$ po tokenach hipotezy do sumy po wszystkich tokenach, porównywany między metodami i modelami.
- **Opcjonalne pomysły (do rozważenia, poza obecnym planem):**
    - dodatkowy baseline tylko-hipoteza (TF-IDF + regresja logistyczna na samej hipotezie) jako diagnostyka skali obciążenia w naszych danych,
    - SNLI-hard jako dodatkowy lub alternatywny źródłowy zbiór do stałego podzbioru testowego wyjaśnień (pytanie, czy jest dostępny w Hugging Face Datasets).
- **Powiązanie z e-SNLI:** ludzkie podświetlenia w e-SNLI nie muszą pokrywać się z tym, na czym model faktycznie polega. Jeśli model używa słów-wskaźników (np. negacji), niska zgodność z człowiekiem nie oznacza złej metody, tylko możliwą różnicę między wiernością a wiarygodnością. To spójne z rozróżnieniem _faithful_ i _plausible_ z notatek o Wiegreffe i Pinter oraz Bastings i Filippova (hipoteza do sprawdzenia).
- **Zastrzeżenie przy cytowaniu:** wyniki dotyczą BiLSTM z max-poolingiem i zamrożonym GloVe, nie DistilBERT. Skala obciążenia w naszych modelach może być inna.
- **Metod adversarialnych nie bierzemy**, bo naszym przedmiotem jest ocena wyjaśnień, nie debiasing modeli.

## Cytaty (krótkie, ze stronami)

- "with only small drops in NLI accuracy" (abstrakt, s. 256)

## Pytania i wątpliwości

- Jak duże jest obciążenie hipotezy dla naszych modeli (TF-IDF, LSTM/CNN, DistilBERT) i czy widać je w rozkładzie ważności między przesłanką a hipotezą?
- Czy dołączyć SNLI-hard lub baseline tylko-hipoteza do planu, czy tylko opisać jako ograniczenie? Decyzja zespołu.
- Do przeczytania: Gururangan i in. 2018 (_Annotation Artifacts in NLI Data_), Poliak i in. 2018 (_Hypothesis Only Baselines in NLI_), Elazar i Goldberg 2018. Jeśli e-SNLI nie ma jeszcze własnej notatki, warto ją dodać (Camburu i in. 2018, informacja z pamięci, do weryfikacji).
- Zweryfikować w PDF: rysunki 1-3 oraz poprawną interpretację kolumn Tabeli 3.