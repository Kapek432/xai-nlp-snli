# [Chefer, Gur i Wolf, 2021b] Generic Attention-model Explainability for Interpreting Bi-Modal and Encoder-Decoder Transformers

**Link:** https://arxiv.org/abs/2103.15679 (PDF: https://arxiv.org/pdf/2103.15679), ICCV 2021 (informacja z pamięci, w pobranym tekście brak danych o konferencji, do potwierdzenia)  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (tekst główny i dodatki A-F). Rysunków (Fig. 1-6) nie widziałem, więc wnioski o nich opieram wyłącznie na opisie w tekście. Numerów stron nie mam, odwołuję się do sekcji.  
**Grupa tematyczna:** attention / metoda (rozwinięcie attention rollout o gradienty)

*Oznaczenie "2021b" ustawiam tymczasowo, żeby odróżnić tę pracę od Chefer i in. 2021 "Transformer interpretability beyond attention visualization" (arXiv 2012.09838), oznaczonej w pracy jako [5]. Ujednolicić z resztą notatek.*

---

## Problem i teza

Istniejące metody wyjaśniania transformerów opierają się niemal wyłącznie na self-attention i nie obsługują co-attention (modele dwumodalne, np. LXMERT) ani encoder-decoder (np. DETR). Autorzy proponują, że ich zdaniem pierwszą metodę, która działa dla wszystkich trzech typów: czystego self-attention, self-attention z co-attention i encoder-decoder. Teza: ich metoda wypada lepiej od baseline'ów przeniesionych z wyjaśniania jednomodalnego, a przy okazji jest prostsza od [5], bo nie wymaga LRP, tylko kilku hooków na modułach attention.

## Metoda

- **Mapy istotności:** dla każdej pary kolejnych oddziaływań utrzymuje się macierz $R$. Dla self-attention $R^{ss}$ jest inicjalizowana macierzą jednostkową (przed attention każdy token zawiera tylko siebie), dla oddziaływań dwumodalnych $R^{sq}$ zerami.
- **Uśrednienie głów ważone gradientem** (wspólne z [5], ale tu na surowym attention, bez LRP):
    $$\bar{A} = \mathbb{E}_h\big((\nabla A \odot A)^+\big), \qquad \nabla A = \frac{\partial y_t}{\partial A}$$
    gdzie $y_t$ to wyjście dla klasy $t$, $\odot$ to iloczyn Hadamarda, $(\cdot)^+$ zeruje wartości ujemne, a $\mathbb{E}_h$ to średnia po głowach. Uzasadnienie: głowy różnią się ważnością (Voita i in. 2019), więc zwykła średnia zniekształca mapę.
- **Aktualizacja dla self-attention** (reguły 6-7): $R^{ss} \leftarrow R^{ss} + \bar{A}\,R^{ss}$. Residual jest uwzględniony przez sam dodatek poprzedniej wartości $R$ (w pracy wskazują na podobieństwo do dodania macierzy jednostkowej u Abnara i Zuidemy), a nie przez mieszankę $0.5\,W + 0.5\,I$ z renormalizacją.
- **Reguły dwumodalne** (10-11): z normalizacją wierszy części $\hat{R}^{xx} = R^{xx} - I$ do sumy 1, żeby wpływ kontekstu i wpływ własny tokenu były porównywalne. Dla naszego projektu (tylko self-attention) te reguły nie są potrzebne.
- **Odczyt dla klasyfikacji:** wiersz tokenu [CLS] w odpowiedniej macierzy $R$ daje istotność per token.
- **Zależność od klasy:** gradient liczony jest względem wybranej klasy, więc w odróżnieniu od oryginalnego rollout (jedna mapa niezależna od klasy) wynik jest zależny od klasy.
- **Koszt i implementacja:** jeden przebieg w przód i jeden wstecz, hooki na macierzach attention. Autorzy podkreślają, że LRP wymaga własnej implementacji wszystkich warstw, a ich metoda nie.

## Dane i konfiguracja eksperymentów

- **VisualBERT** (czysty self-attention na sklejonych tokenach) i **LXMERT** (self-attention plus co-attention), zadanie VQA. 10 000 losowych próbek z walidacji, modele wstępnie wytrenowane.
- **Test perturbacyjny:** tokeny jednej modalności usuwa się stopniowo od najważniejszych (positive) lub od najmniej ważnych (negative), mierząc top-1 accuracy. Raportowane jest pole pod krzywą (AUC). Positive: im mniejsze, tym lepiej. Negative: im większe, tym lepiej. Accuracy nie spada do zera, bo druga modalność pozostaje nienaruszona.
- **DETR** (encoder-decoder), 5000 próbek MS COCO, wyjaśnienia użyte jako słabo nadzorowane maski segmentacji (próg Otsu), metryki AP i AR. Dla wszystkich metod obniżono minimalne IoU z 0,5 do 0,2.
- **ViT-Base** na ImageNet, żeby porównać się z [5] w jego własnym środowisku.
- **Baseline'y:** raw attention (ostatnia warstwa), rollout, Grad-CAM na attention, partial LRP (Voita), Transformer attribution [5]. Nie ma Integrated Gradients, LIME ani SHAP.
- **Ablacje:** bez normalizacji (Eq. 8-9), bez agregacji (bez dodawania poprzedniej macierzy), bez self-attention w regule 10.

## Wyniki i wnioski

- **LXMERT, obraz** (zmiana względem baseline'ów dwumodalnych jest największa): AUC negative 63,24 (ta metoda) vs 58,64 (rollout), positive 51,10 vs 57,23 (Tabela 5).
- **LXMERT, tekst (pytanie), czyli self-attention:** metoda jest praktycznie równa [5]: negative 48,70 vs 48,24, positive 21,61 vs 21,68. Dla porównania raw attention 38,32 / 32,56, a rollout 32,05 / 39,29 (Tabela 5).
- **ViT, klasa przewidziana** (Tabela 2): negative 54,61 (ta metoda), 54,16 ([5]), 53,10 (rollout), 45,55 (raw). Positive 17,32 (ta metoda), 17,03 ([5]), 20,05 (rollout), 23,99 (raw). Różnice między tą metodą a [5] autorzy sami nazywają "mild".
- **DETR, segmentacja** (Tabela 1, AP): rollout 0,1, raw 5,6, [5] 7,2, ta metoda 13,1.
- **Wniosek o LRP:** autorzy twierdzą, że LRP w uśrednianiu głów jest zbędne (wyniki z LRP są niemal identyczne albo nieco gorsze) i zalecają je pominąć (Dodatek E).
- **Ablacje:** największy wpływ ma agregacja (bez niej spadek na DETR AP do 0,1, a na LXMERT positive text do 41,72), a normalizacja i self-attention w regule 10 dają mniejsze, ale konsekwentne pogorszenie na DETR.

## Ograniczenia

- **Brak NLP w sensie klasyfikacji tekstu:** tekst pojawia się tylko jako pytanie w VQA (tokeny pytania w VisualBERT i LXMERT). Nie ma sentymentu, NLI ani pojedynczego zbioru tekstowego. Wniosków nie można przenosić na SST-2 czy SNLI bez własnego sprawdzenia.
- **Brak porównania z IG, LIME, SHAP.** "Superior to all existing methods" dotyczy wyłącznie wybranych baseline'ów attention, Grad-CAM i LRP. Dla nas to kluczowa luka, bo właśnie te metody mamy w planie.
- **Metryka to accuracy, nie pewność klasy:** test perturbacyjny mierzy spadek accuracy w funkcji odsetka usuniętych tokenów (AUC), a ERASER (nasz wybór) mierzy spadek prawdopodobieństwa przewidzianej klasy. Są koncepcyjnie bliskie (positive przypomina comprehensiveness, negative sufficiency), ale nie identyczne. W zrozumianym przeze mnie tekście nie ma opisu, czym zastępuje się usunięty token, więc ryzyko OOD (por. Hooker i in. 2019, w notatce Bastingsa i Filippovej) nie jest tu omówione.
- **Brak odchyleń i testów istotności.** Różnica 48,70 vs 48,24 czy 54,61 vs 54,16 nie ma przedziałów ufności, więc wniosku "LRP jest zbędne" nie można uznać za mocno udowodniony, tylko za spójny z danymi.
- **Segmentacja DETR obciążona doborem progu:** obniżenie IoU do 0,2 i pominięcie małych obiektów (przypis w Sekcji 5) zmienia skalę wyników. Przy surowszym progu baseline'y są ledwie lepsze od losowości, a ta metoda tylko 2-3 razy lepsza od losowości.
- **Silne zastrzeżenia o rollout są z drugiej ręki:** twierdzenie, że rollout nie rozróżnia wkładu dodatniego i ujemnego, autorzy przytaczają za [5], tu nie jest testowane osobno.
- **Wyniki rollout są niespójne między modelami:** na ViT rollout bije raw attention (53,10 vs 45,55), a na tekście LXMERT jest od niego gorszy (32,05 vs 38,32 przy negative). W tekście nie znalazłem wyjaśnienia tej różnicy. Szczegóły implementacji rollout w ich baseline'ie (residual, uśrednianie głów) opisane są tylko jako "following [1]".
- **Nieujemność:** po $(\cdot)^+$ wynik nie ma znaku, więc nie rozróżnia słów wspierających i przeczących klasie, w odróżnieniu od IG, LIME i SHAP.

## Związek z naszym projektem

- [x] bierzemy metodę (opcjonalnie, jako wariant)
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Wariant rollout z gradientem (opcjonalnie):** dla DistilBERT (sam self-attention) ta metoda sprowadza się do $\bar{A} = \mathbb{E}_h((\nabla A \odot A)^+)$ i $R \leftarrow R + \bar{A} R$, czyli kodu na kilkanaście linii: `output_attentions=True`, retain gradientów attention, `backward` od logitu klasy, mnożenie macierzy po warstwach. Plan zakłada tylko klasyczny rollout, więc to opcjonalne rozszerzenie w Etapie 2 lub 3 (do decyzji, wymaga zapisania w dokumentacji). Koszt obliczeniowy to jeden przebieg w tył na przykład, czyli o rzędy wielkości mniej niż LIME i SHAP.
- **Poprawka do ustaleń z notatki Abnar i Zuidema:** tam zapisałem, że rollout daje jedną mapę niezależną od klasy i że wiersze sumują się do 1. W wariancie gradientowym mapa zależy od klasy ($y_t$), a wiersze po $(\cdot)^+$ i sumowaniu nie są znormalizowane. Konsekwencje:
    - **NLI:** wariant gradientowy jest klasowo-specyficzny, więc nadaje się do porównania z IG, LIME i SHAP liczonymi względem przewidzianej klasy. Klasyczny rollout tego nie ma.
    - **Agregacja podsłów do słów:** sumowanie jest nadal sensowne do rankingu top-k w obrębie jednego przykładu, ale skala nie jest znormalizowana między przykładami (do opisania).
    - **Który wynik porównywać:** dla spójności z IG i innymi metodami proponuję klasę przewidzianą, a nie docelową. Tabela 2 pokazuje lekką przewagę klasy docelowej, ale to tylko ViT (do potwierdzenia na naszych danych).
- **Tokeny specjalne (moja uwaga, wniosek z konstrukcji):** ponieważ $R^{ss}$ startuje od macierzy jednostkowej, wiersz [CLS] ma w kolumnie [CLS] wartość co najmniej 1. Ten element trzeba wyłączyć z rankingu top-k razem z [SEP], bo inaczej zdominuje ranking. W pracy tego nie omówiono.
- **NLI:** odpowiada przypadkowi VisualBERT, gdzie oba wejścia są sklejone w jedną sekwencję rozdzieloną [SEP], a wynik czytamy z wiersza [CLS] jednej macierzy $R^{(t+i,t+i)}$. Dla pary przesłanka-hipoteza dostaniemy więc istotność obu zdań z jednego przebiegu, bez reguł dwumodalnych.
- **Argument do dyskusji:**
    - zarzut, że czysty rollout nie uwzględnia sygnału klasy, ma tu konkretną odpowiedź: gradient. To jest hybryda attention i gradientu, więc wpisuje się w tezę Bastingsa i Filippovej, że lepiej łączyć attention z saliency niż traktować attention samo,
    - wynik "rollout na tekście LXMERT gorszy od raw attention" jest ostrzeżeniem, że hipoteza z notatki Abnara i Zuidemy (rollout niewiele lepszy od raw attention na DistilBERT/SST-2) może się potwierdzić także w naszych krzywych. Trzeba raportować raw attention jako dodatkowy punkt odniesienia obok rollout.
- **Metryka:** ich test positive/negative to wariant z accuracy, a nie z pewnością klasy. Nie zastępuje comprehensiveness i sufficiency z ERASER, ale można go wspomnieć w sekcji o ocenie jako spokrewniony.
- **Tło:** taksonomia z pracy (attention maps, gradient, relevancy maps) i fakt, że LRP wymaga własnej implementacji warstw, co uzasadnia, czemu LRP nie bierzemy do projektu.

## Cytaty (krótkie, ze stronami)

- "only requires a few simple hooks" (Sekcja 4, o koszcie implementacji; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Czy gradientowy rollout na DistilBERT daje na SST-2 i SNLI wyraźnie lepsze krzywe comprehensiveness/sufficiency niż klasyczny rollout i raw attention? Do sprawdzenia, jeśli dodamy wariant.
- Jak w Hugging Face `transformers` wyciągnąć gradienty macierzy attention w DistilBERT (retain grad na attention probs, tryb eager attention zamiast SDPA)? Do sprawdzenia w używanej wersji.
- Jakie dokładnie są szczegóły rollout w ich baseline'ie (residual, uśrednianie głów, czy dodają macierz jednostkową)? W tekście jest tylko "following [1]". Warto sprawdzić kod (github.com/hila-chefer/Transformer-MM-Explainability) przed porównaniem naszych wyników z ich.
- Czy usuwany token jest zastępowany specjalnym tokenem, czy wycinany? W tekście nie znalazłem opisu, kod powinien to rozstrzygać.
- Do przeczytania: Chefer i in. 2021 (arXiv 2012.09838, [5]). Z pamięci ta praca zawiera ocenę na tekście (BERT na zadaniu z benchmarku ERASER), co byłoby bezpośrednim punktem odniesienia dla naszej metryki, ale to do potwierdzenia po lekturze. Dalej Voita i in. 2019 (ważność głów), Jain i Wallace 2019, Wiegreffe i Pinter 2019.
- Zweryfikować: dane konferencji (ICCV 2021), numery stron cytatów.