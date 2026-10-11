# [Neely i in., 2022] A Song of (Dis)agreement: Evaluating the Evaluation of Explainable Artificial Intelligence in Natural Language Processing

**Link:** https://arxiv.org/abs/2205.04559 (PDF: https://arxiv.org/pdf/2205.04559), arXiv z maja 2022 (rok wnioskuję z numeru). Wydarzenie: w pobranym tekście brak nazwy, do potwierdzenia. Praca rozwija wcześniejszy artykuł z warsztatu ICML 2021 ("Order in the court", cytowany w tekście). Kod autorów: github.com/sfschouten/court-of-xai  
**Autorzy:** M. Neely, S. F. Schouten, M. Bleeker, A. Lucic (Uniwersytet Amsterdamski)  
**Data czytania:** 2026-10-11  
**Status:** przeczytany dokładnie (tekst główny wraz z dodatkami A-D). Rysunku 1 (heatmapy) nie widziałem, korzystam z opisu w tekście i podpisu. Tabele czytałem w postaci tekstowej, więc nie widać kolorowania komórek. Pod Tabelą 9 (dokładność na zbiorze walidacyjnym) w pobranym tekście brakuje podpisu.  
**Grupa tematyczna:** attention / ocena wyjaśnień

---

## Problem i teza

Po Jain i Wallace (2019) rozpowszechniło się podejście "agreement as evaluation": uznaje się, że wyjaśnienie oparte na attention jest wiarygodne, jeśli jego ranking ważności tokenów jest silnie skorelowany z rankingami z metod feature attribution. Autorzy sprawdzają, czy ta miara ma sens, na dwa sposoby: (i) porównują attention z pięcioma nowszymi metodami atrybucji (nie tylko z gradient × wejście i leave-one-out), (ii) rozszerzają analizę z BiLSTM na transformer (DistilBERT) i na zadania z parami zdań. Wniosek: attention nie koreluje silnie z żadną z metod, ale dla DistilBERT **żadne dwie metody nie korelują silnie ze sobą** (poza parami, które współdzielą implementację). Stąd teza, że korelacja rang nie powinna być miarą jakości wyjaśnień attention. Autorzy zaznaczają, że nie rozstrzygają sporu "czy attention to wyjaśnienie", tylko kwestionują ten jeden sposób oceny.

## Metoda

To nie jest nowa metoda wyjaśniania, tylko przegląd empiryczny istniejących.

- **Definicje:** wyjaśnienie to wektor ważności tokenów, który daje ranking. Zgodność dwóch metod $A$ i $B$ to średnia po instancjach korelacji Kendalla:
  $$\mathrm{agreement}(A,B) = \frac{1}{|X|}\sum_{x \in X} \tau\big(r_A(x),\, r_B(x)\big), \qquad \tau = \frac{C - D}{\binom{n}{2}}$$
  gdzie $C$ i $D$ to liczby par zgodnych i niezgodnych (wzór dla rankingów bez remisów, autorzy nie podają, którego wariantu $\tau$ użyli). Spearman i Pearson dały podobne wyniki (przypis, wyników nie pokazano).
- **Metody atrybucji (Captum):** LIME (tokeny jako cechy, maskowanie, 1000 próbek), Integrated Gradients, DeepLIFT, Grad-SHAP (oparty na IG), Deep-SHAP (oparty na DeepLIFT). Gdzie to ma sens, baseline to token **pad**. Nie podano, jak agregowano atrybucje z wymiarów embeddingu do tokenów.
- **Attention:**
    - DistilBERT: **attention rollout** (Abnar i Zuidema) liczony dla tokenu `[CLS]` z ostatniej warstwy. Surowe wagi głowic odrzucono, bo informacja miesza się między warstwami (Brunner i in.). W dodatku B także attention flow, tylko bez IMDb (zbyt kosztowne),
    - BiLSTM: surowe wagi attention (jednowarstwowy enkoder dwukierunkowy, addytywne attention bez zapytania, jak u Jain i Wallace). W zadaniach z parami zdań każde zdanie jest kodowane i ma attention osobno.
- **Pary zdań w DistilBERT:** sklejane przez `[SEP]` (jedna sekwencja).

## Dane i konfiguracja eksperymentów

- **Zadania jednosekwencyjne:** SST-2 i IMDb (te same podziały i preprocessing co Jain i Wallace, dodatkowo odcięcie sekwencji dłuższych niż 240 tokenów, co zostawia ok. 78% IMDb).
- **Zadania z parą sekwencji:** MNLI (test z angielskiej części XNLI, bo MNLI nie ma publicznego testu), SNLI, Quora Question Pairs (własny podział 80/10/10, odcięcie par o łącznej długości 200 tokenów lub więcej).
- **Modele:** DistilBERT (base-uncased, ok. 67 mln parametrów, AdamW) i BiLSTM (embedding 300 z FastText, ukryty 128, ok. 12,5 mln parametrów, AMSGrad). Trening w AllenNLP, maks. 40 epok, early stopping z cierpliwością 5. **Po trzy modele z różnymi ziarnami** na każdą konfigurację.
- **Wyjaśnienia:** 500 losowych instancji z testu na zbiór, dla każdego z modeli.
- **Dokładność (Tabela 3, test, softmax):** DistilBERT: MNLI 0,779, Quora 0,888, SNLI 0,871, IMDb 0,890, SST-2 0,842. BiLSTM: 0,667 / 0,830 / 0,807 / 0,872 / 0,826.

## Wyniki i wnioski

Wartości to średnie Kendall $\tau$ (Tabele 1, 2; odchylenia w Tabelach 5, 6).

| Porównanie | SST-2 | IMDb | SNLI | MNLI | Quora |
|---|---|---|---|---|---|
| DistilBERT: rollout vs pozostałe metody (zakres) | 0,05-0,14 | 0,13-0,25 | 0,14-0,22 | 0,19-0,27 | 0,05-0,23 |
| BiLSTM: attention vs pozostałe metody (zakres) | 0,11-0,14 | 0,20-0,25 | 0,22-0,32 | 0,20-0,25 | 0,01-0,10 |
| DistilBERT: IG vs Grad-SHAP | 0,50 | 0,55 | 0,39 | 0,48 | 0,47 |
| DistilBERT: IG vs DeepLIFT | 0,05 | 0,14 | 0,10 | 0,22 | 0,06 |
| DistilBERT: Grad-SHAP vs Deep-SHAP | 0,04 | 0,11 | 0,09 | 0,18 | 0,05 |
| BiLSTM: IG vs DeepLIFT | 0,87 | 0,73 | 0,25 | 0,50 | 0,29 |

- **RQ1 (architektura):** zgodność między metodami jest dla DistilBERT wyraźnie niższa niż dla BiLSTM. Jedyne umiarkowane korelacje w DistilBERT to pary, które współdzielą implementację (IG z Grad-SHAP, DeepLIFT z Deep-SHAP, ok. 0,4-0,6). Zgodność attention z resztą jest niska w obu architekturach.
- **RQ2 (zadanie):** dla BiLSTM zgodność metod jest wyraźnie wyższa na zadaniach jednosekwencyjnych (IG vs Grad-SHAP ok. 0,94-0,97 na SST-2 i IMDb, ok. 0,65-0,81 na parach). Dla DistilBERT takiego rozróżnienia nie widać.
- **Zaskoczenie autorów:** Grad-SHAP i Deep-SHAP to dwie wersje tego samego algorytmu (SHAP), a w DistilBERT prawie nie korelują (0,04-0,18). Autorzy tego nie wyjaśniają.
- **Podobne podświetlenia, niska korelacja (sekcja 6.2):** dla przykładu z SST-2 metody podświetlają mniej więcej te same słowa (np. "technically"), a średnia $\tau$ wynosi 0,01. Pełny ranking jest wrażliwy na pozycje mało ważnych tokenów w ogonie.
- **Attention flow (dodatek B):** też niska zgodność z atrybucjami, mimo że Ethayarajh i Jurafsky twierdzą, że attention flow to wartości Shapleya. Najwyższa wartość to 0,24 (Quora, IG).
- **Użyteczność attention (dodatek A, Tabela 3):** w BiLSTM zastąpienie attention rozkładem jednostajnym zmienia dokładność najwyżej o ok. 1-2 punkty procentowe (np. MNLI 0,659 vs 0,667, IMDb 0,874 vs 0,872). W DistilBERT różnica jest duża na NLI (MNLI 0,599 vs 0,779, SNLI 0,770 vs 0,871), a mała na SST-2 i IMDb (0,823 vs 0,842 i 0,879 vs 0,890).
- **Rekomendacja autorów:** nie używać korelacji rang jako miary jakości wyjaśnień attention, testować wiele metod i angażować człowieka (human-in-the-loop), ewentualnie łączyć to z metrykami z Atanasova i in. Dalsza praca: dane zabawkowe z jednym znanym, poprawnym rankingiem.

## Ograniczenia

- **Brak miary wierności.** Praca nie sprawdza, która metoda jest wierna modelowi. Niska zgodność jest zgodna z kilkoma interpretacjami (wiele równie dobrych wyjaśnień, albo część metod jest po prostu niewierna) i same korelacje ich nie rozróżniają. Argument o braku jednego "idealnego" wyjaśnienia (sekcja 6.3) jest teoretyczny, nie testowany.
- **Pełny ranking Kendalla.** Autorzy przyznają, że to zbyt surowa miara, a top-$k$ opisują tylko słownie (Treviso i Martins: dynamiczne $k$ działa lepiej niż stałe, Krishna i in.: niezgodność utrzymuje się dla stałego i dynamicznego $k$), sami top-$k$ nie liczą. **Dla nas to ważne: ta luka jest dokładnie tym, co mierzą nasze krzywe top-k%.**
- **Różnica między modelami jest mniejsza, niż sugeruje abstrakt.** Teza "dla DistilBERT zgodność jest niższa" dotyczy głównie zgodności atrybucji między sobą (np. SST-2, IG vs DeepLIFT: 0,87 w BiLSTM, 0,05 w DistilBERT). Dla zgodności samego attention z resztą różnica jest mała (wartości z tabeli powyżej leżą w podobnych przedziałach), a w pojedynczych komórkach DistilBERT ma nawet wyższą wartość (MNLI, rollout vs LIME: 0,27 vs 0,20 w BiLSTM).
- **Niepewność:** odchylenia standardowe są duże względem średnich (np. SST-2, DistilBERT, rollout vs IG: $0{,}051 \pm 0{,}168$), brak testów istotności. W tekście nie jest jasne, czy odchylenie liczone jest po instancjach, czy po ziarnach. Różnic rzędu 0,05-0,1 między komórkami nie należy interpretować.
- **Zadanie i architektura splecione ze zbiorem:** "jedno- vs dwusekwencyjne" jest mieszane z długością tekstu (IMDb obcięte do 240 tokenów, SST-2 krótkie), a w BiLSTM pary mają osobne attention, w DistilBERT jedną sklejoną sekwencję. Różnice nie wynikają więc wyłącznie z natury zadania.
- **Jeden transformer, jedna wersja attention:** tylko DistilBERT i rollout z `[CLS]` z ostatniej warstwy, brak BERT-base, brak analizy głowic czy warstw. Tylko angielski i klasyfikacja.
- **Baseline pad:** użyty dla IG, DeepLIFT, SHAP bez analizy wrażliwości. Enguehard (2023) pokazuje, że baseline mocno zmienia jakość IG, więc część niskiej zgodności może być artefaktem tego wyboru (hipoteza, praca tego nie testuje).
- **Brak oceny szumu między uruchomieniami tej samej metody** (LIME jest losowy, a trzy ziarna modeli są uśredniane). Nie wiadomo więc, jaka zgodność jest w ogóle osiągalna ("sufit"), co utrudnia interpretację liczb.
- **Brak adnotacji ludzkich.** Autorzy chcieli użyć benchmarku Ding i Koehn, ale nie ma w nim adnotacji dla każdego tokenu, więc nie da się z nich zrobić rankingu.
- **Dokładność SST-2:** DistilBERT osiąga 0,842, czyli wyraźnie mniej niż zwykle raportuje się dla tego zbioru (zwykle ok. 90% i więcej, informacja z pamięci, do sprawdzenia). Przyczyna nie jest podana (możliwa różnica wynika z podziału lub preprocessingu z Jain i Wallace, ale to tylko przypuszczenie).

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Najbliższa praca do naszego układu:** te same zbiory (SST-2, IMDb, SNLI), ten sam model (DistilBERT), ten sam stos (Captum: IG, LIME, Grad-SHAP, Deep-SHAP, DeepLIFT) i ta sama wersja attention (rollout z `[CLS]`). Tabele 1 i 2 dają **wartości odniesienia** dla naszej analizy zgodności metod: jeśli rollout vs IG na DistilBERT dla SST-2 wyjdzie nam rzędu 0,05-0,15, to jest zgodne z literaturą, a wartości dużo wyższe lub niższe warto sprawdzić pod kątem różnic w wyborze baseline'u, agregacji tokenów i filtrowania tokenów specjalnych (to hipoteza robocza, nie próg poprawności).
- **Rola zgodności w naszej ewaluacji:** praca wzmacnia decyzję, że rdzeniem są metryki wierności (comprehensiveness i sufficiency z ERASER), a zgodność rang jest analizą opisową. W dokumentacji sformułowanie "metody się nie zgadzają" nie powinno oznaczać "któraś jest zła". Zgodność można raportować obok wierności i pokazać, czy metody o wyższej wierności są też bardziej zgodne (to nasze pytanie, nie wynik pracy).
- **Argument za krzywymi top-k%:** przykład z $\tau = 0{,}01$ przy podobnych podświetleniach to gotowa motywacja dla analizy opartej na górnych $k$% tokenów. Do rozważenia jako uzupełnienie $\tau$: nakładanie się zbiorów top-$k$ (np. Jaccard) w funkcji $k$. To mój pomysł, praca go nie stosuje.
- **Baseline `[PAD]` vs `[MASK]` (połączenie z Enguehard):** praca używa `[PAD]` dla wszystkich metod bazujących na baseline'ie. W Etapie 2 można zmierzyć, jak zmienia się zgodność IG z innymi metodami (np. z DeepLIFT, który w tej pracy ma na DistilBERT $\tau$ rzędu 0,05-0,22) po zmianie baseline'u. To by rozstrzygało, czy niska zgodność jest własnością metod, czy wyboru parametru.
- **Stabilność (do naszego planu):** brak w tej pracy zgodności metody z samą sobą między ziarnami i uruchomieniami. Nasz dodatkowy punkt "stabilność" może to uzupełnić i da "sufit" zgodności do interpretacji wyników (np. LIME vs LIME z innym ziarnem).
- **Attention a sens porównania z rollout:** Tabela 3 pokazuje, że w BiLSTM attention prawie nie wpływa na dokładność, a w DistilBERT wpływa (zwłaszcza na NLI). To wspiera ostrożność przy przenoszeniu wniosków z Jain i Wallace i Serrano i Smith (BiLSTM, HAN) na transformer: tam attention ma funkcję, a mimo to rollout słabo zgadza się z atrybucjami. Przyczyn nie rozstrzygamy (praca ich nie bada). Zastrzeżenie przy cytowaniu: wniosek dotyczy rollout z `[CLS]` z ostatniej warstwy, nie wszystkich wariantów attention w transformerach.
- **Szczegóły implementacyjne do zapisania w naszej dokumentacji:** praca nie podaje, jak agregowano atrybucje z wymiarów embeddingu i podsłów oraz czy `[CLS]` i `[SEP]` wchodzą do rankingu. U nas obowiązuje agregacja do słów (Plan, Etap 2), więc tę decyzję trzeba opisać wprost, bo wpływa na $\tau$.
- **e-SNLI:** praca nie mogła użyć adnotacji ludzkich z powodu braku pełnych rankingów. U nas e-SNLI daje podświetlenia słów, więc porównanie z człowiekiem jest możliwe, ale tylko jako zgodność z ludzką intuicją, a nie wierność modelowi (rozróżnienie Jacovi i Goldberg, do potwierdzenia po przeczytaniu).
- **Powiązanie z wcześniejszymi notatkami:** rozszerza protokół Jain i Wallace (ten sam $\tau$, te same zbiory SST i IMDb, SNLI), jest zbieżna z wnioskiem Serrano i Smith (attention nie jest dobrym rankingiem), cytuje Bastings i Filippova oraz używa rollout z Abnar i Zuidema, a wybór baseline'u łączy się z Enguehard. Grupa "attention / ocena wyjaśnień" ma teraz pięć notatek, więc akapit syntezy ma już solidne podstawy (nadal zalecane przeczytanie Wiegreffe i Pinter 2019, żeby akapit nie był jednostronny).

## Cytaty (krótkie, ze stronami)

- "stop using rank correlation as an evaluation metric" (abstrakt, s. 1; numer strony do potwierdzenia z PDF)

## Pytania i wątpliwości

- Jak dokładnie agregowano atrybucje z embeddingów i podsłów do tokenów i czy tokeny specjalne wchodzą do rankingu? Do sprawdzenia w kodzie (court-of-xai).
- Dlaczego Grad-SHAP i Deep-SHAP tak słabo korelują na DistilBERT (0,04-0,18)? Do sprawdzenia, jakie rozkłady baseline'ów i ile próbek używa Captum w obu przypadkach (wygląda to na różnice w aproksymacji, ale to przypuszczenie).
- Czy odchylenia w Tabelach 5 i 6 są liczone po instancjach, czy po ziarnach?
- Którego wariantu Kendalla użyto (a, b), i jak traktowane są remisy (np. zerowe atrybucje DeepLIFT)?
- Jak zmieni się zgodność przy baseline'ie `[MASK]` zamiast `[PAD]`? Do zmierzenia w Etapie 2 (patrz Enguehard).
- Czy zgodność w top-$k$ jest wyraźnie wyższa niż dla pełnego rankingu? Autorzy zostawiają to otwarte, my mamy do tego metryki.
- Do przeczytania: Krishna i in. 2022 (disagreement problem, arXiv 2202.01602), Atanasova i in. 2020 (diagnostic study), Wiegreffe i Pinter 2019, Ethayarajh i Jurafsky 2021 (attention flow jako Shapley), Feldhus i in. 2021 (Thermostat), Treviso i Martins 2020, Jacovi i Goldberg 2020.
- Zweryfikować: nazwę wydarzenia i rok publikacji, numer strony cytatu, zawartość Rysunku 1, niską dokładność DistilBERT na SST-2 (0,842).
