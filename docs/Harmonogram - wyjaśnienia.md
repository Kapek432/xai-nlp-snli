---
tags:
  - studio-projektowe
  - xai
  - nlp
data: 2026-10-10
---

# Harmonogram - wyjaśnienia (ściąga do prezentacji)

Notatki pomocnicze do prezentacji harmonogramu projektu "Wyjaśnialność sieci neuronowych przetwarzających język naturalny". Każde pojęcie z harmonogramu ma tu krótkie wyjaśnienie, wzór (jeśli jest) i informację, po co jest w projekcie. Przykłady zdań są przetłumaczone na polski dla ilustracji, oryginalne zbiory są po angielsku.
## Mapa: pojęcie, rola w projekcie, sekcja

| Pojęcie                                        | Rola w projekcie                                       | Sekcja   |
| ---------------------------------------------- | ------------------------------------------------------ | -------- |
| SST-2                                          | zadanie: analiza sentymentu                            | 1.1      |
| SNLI                                           | zadanie: NLI oraz analiza artefaktów hipotezy          | 1.2      |
| e-SNLI                                         | opcjonalnie: zgodność wyjaśnień z ludźmi               | 1.3      |
| TF-IDF + regresja logistyczna                  | baseline interpretowalny, dokładne atrybucje do testów | 2.1      |
| BiLSTM / CNN                                   | model pośredniej złożoności                            | 2.2      |
| DistilBERT (BERT)                              | główny model, tu działa attention rollout              | 2.3      |
| Integrated Gradients                           | metoda gradientowa, własna implementacja               | 3.1      |
| LIME, SHAP                                     | metody perturbacyjne (czarna skrzynka)                 | 3.2, 3.3 |
| Attention rollout                              | metoda specyficzna dla transformera                    | 3.4      |
| Occlusion, gradient x wejście, losowe ważności | punkty odniesienia                                     | 4        |
| comprehensiveness, sufficiency                 | ocena wierności                                        | 5        |
| udział hipotezy $M_H$, test interwencyjny      | analiza artefaktów                                     | 6        |
| ablacje                                        | wpływ wyborów konstrukcyjnych                          | 7        |

## Oznaczenia

| Symbol | Znaczenie |
| --- | --- |
| $x$ | wejście modelu (tekst; dla NLI para $(P, H)$) |
| $P$, $H$ | przesłanka (premisa) i hipoteza, także jako zbiory ich słów |
| $F(x)$ | wyjście modelu, względem którego liczymy atrybucje (logit lub prawdopodobieństwo klasy) |
| $z_c$, $p_c$ | logit i prawdopodobieństwo klasy $c$ |
| $\hat{y}$ | klasa przewidziana przez model |
| $p(\hat{y} \mid x)$ | prawdopodobieństwo przewidzianej klasy dla wejścia $x$ |
| $a_i$ | ważność (atrybucja) $i$-tego słowa |
| $r_k$ | zbiór $k$% najważniejszych słów według wyjaśnienia |
| $x'$ | wejście odniesienia (baseline) w Integrated Gradients |
| $m$ | liczba kroków całkowania w Integrated Gradients |

---

## 1. Zbiory danych

### 1.1 SST-2 (Stanford Sentiment Treebank, wersja binarna)

- **Zadanie:** klasyfikacja sentymentu, etykieta pozytywny (1) lub negatywny (0).
- **Źródło:** recenzje filmowe z Rotten Tomatoes. Zbiór opracował zespół Richarda Sochera (Stanford, 2013). Jest częścią benchmarku GLUE.
- **Struktura oryginału (SST):** każde zdanie zostało rozłożone na binarne drzewo składniowe, a **każdy węzeł** (słowo, fraza, całe zdanie) dostał ręczną ocenę w skali 5-stopniowej.
- **Wersja SST-2:** odrzucono klasę neutralną i uproszczono do dwóch klas.

```
        [ Prawdziwe arcydzieło kina ] (+)
                 /            \
    [ Prawdziwe ] (+)    [ arcydzieło kina ] (+)
                           /           \
                 [ arcydzieło ] (+)  [ kina ] (neutralne)
```

**Liczebność (wersja GLUE):**

| Podzbiór | Liczba przykładów | Uwagi |
| --- | --- | --- |
| treningowy | 67 349 | zdania **i frazy** (podfrazy z drzew), nie tylko pełne zdania |
| walidacyjny (dev) | 872 | pełne zdania |
| testowy | 1 821 | pełne zdania, **etykiety ukryte** (ocena tylko przez serwer GLUE) |

**Co to znaczy dla projektu:**

- Etykiet testowych nie mamy, więc jako zbiór testowy do wyjaśnień używamy zbioru walidacyjnego (872 zdania), a walidację do trenowania wydzielamy z części treningowej.
- Wybraliśmy SST-2, a nie IMDB, bo zdania są krótkie (rzędu 20 słów), więc LIME i SHAP są wykonalne czasowo. Recenzje z IMDB bywają dłuższe niż 512 tokenów.
- Test sensowności modelu: czy radzi sobie z negacją ("Nie był to zły film"), ironią i zmianą kontekstu.

### 1.2 SNLI (Stanford Natural Language Inference)

- **Zadanie:** dla pary zdań, przesłanki $P$ i hipotezy $H$, określić relację logiczną. Zadanie nazywa się NLI (_Natural Language Inference_) lub RTE (_Recognizing Textual Entailment_).
- **Autorzy:** Bowman i in., Stanford, 2015. Po raz pierwszy zbiór NLI na tyle duży, by trenować głębokie sieci.
- **Liczebność:** 570 152 par (trening 550 152, walidacja 10 000, test 10 000). Część par nie ma etykiety większościowej (w Hugging Face `label = -1`) i trzeba ją usunąć.

**Trzy klasy (w przybliżeniu równoliczne):**

1. **Entailment (wynikanie):** jeśli $P$ jest prawdziwa, to $H$ musi być prawdziwa.
2. **Contradiction (sprzeczność):** jeśli $P$ jest prawdziwa, to $H$ nie może być prawdziwa.
3. **Neutral (neutralność):** $H$ może być prawdziwa, ale nie musi, bo $P$ nie daje dość informacji.

| Premisa | Hipoteza | Relacja |
| --- | --- | --- |
| Mężczyzna gra na gitarze na scenie. | Ktoś wykonuje muzykę. | wynikanie |
| Mężczyzna gra na gitarze na scenie. | Mężczyzna gra swój autorski utwór. | neutralność |
| Mężczyzna gra na gitarze na scenie. | Mężczyzna śpi w swoim łóżku. | sprzeczność |

**Jak powstał zbiór:**

- **Premisy:** podpisy zdjęć z bazy Flickr30k, czyli opisy konkretnych scen.
- **Hipotezy:** pracownicy crowdsourcingowi (Amazon Mechanical Turk) dostawali premisę i mieli napisać trzy hipotezy: z pewnością prawdziwą, z pewnością fałszywą i możliwą. Mieli założyć, że oba zdania opisują **tę samą scenę**. Dlatego hipoteza o czymś innym często staje się "sprzecznością".
- **Walidacja etykiet:** część par (w tym zbiór walidacyjny i testowy) oceniło dodatkowo kilku annotatorów (łącznie 5 ocen), a etykietą jest większość głosów. Dla niewielkiej części par nie ma większości i dostają etykietę "-". Dokładne liczby zgodności annotatorów sprawdź w artykule Bowmana i in. (patrz sekcja 10).

**Znaczenie dla NLP:**

- Dawne zbiory (np. RTE, SICK) miały co najwyżej kilkanaście tysięcy przykładów. SNLI umożliwił trenowanie LSTM, a potem modeli typu BERT, RoBERTa czy T5.
- Spopularyzował uczenie reprezentacji zdań (np. InferSent, a później Sentence-BERT) oraz podział na architektury dwuwieżowe (_bi-encoders_, osobne kodowanie zdań) i jednowieżowe (_cross-encoders_, kodowanie pary razem).

**Ograniczenia:**

- **Artefakty adnotacji** (_dataset artifacts_): piszący hipotezy używali powtarzalnych schematów, więc modele mogą zgadywać etykietę z samej hipotezy. To jest podstawa naszego RQ3, patrz sekcja 6.
- **Wąska dziedzina:** opisy zdjęć, proste relacje i zdrowy rozsądek, bez wnioskowania prawniczego, medycznego czy abstrakcyjnego.
- **Założenie jednej sceny** wpływa na interpretację testów z podmianą przesłanki (sekcja 6).
- Odpowiedzią na ograniczenia był MultiNLI (MNLI, 2018), z wieloma gatunkami tekstu.

### 1.3 e-SNLI (Extended SNLI)

- **Autorzy:** Camburu i in., NeurIPS 2018. Powstał na potrzeby wyjaśnialnej AI (XAI) w NLP.
- **Motywacja:** SNLI wymaga tylko etykiety. Nie da się sprawdzić, **dlaczego** model ją podał i czy zgadza się to z ludzkim rozumowaniem, czy z przypadkową korelacją.
- **Co dodaje do każdego przykładu:**
  1. **Wyjaśnienie w języku naturalnym** (_Natural Language Explanation_, NLE), czyli zdanie uzasadniające relację.
  2. **Zaznaczone słowa** (_highlights_) w premisie i hipotezie, kluczowe dla decyzji.
- **Przykład:** premisa "Mężczyzna śpi na ławce w parku", hipoteza "Ktoś biega wokół jeziora", etykieta sprzeczność, zaznaczenia: "śpi" i "biega", NLE: "Osoba nie może jednocześnie spać i biegać."
- **Liczebność (z karty zbioru na Hugging Face, orientacyjnie):** trening ok. 549 tys., walidacja ok. 9,8 tys., test ok. 9,8 tys. Czyli prawie cały SNLI, bez par bez etykiety. W treningu jest 1 wyjaśnienie na przykład, w walidacji i teście po 3 od różnych annotatorów.
- **Zastosowania:** modele samo-wyjaśniające się, czyli generujące wynik w postaci
  $$(P, H) \longrightarrow (\text{etykieta},\ \text{wyjaśnienie})$$
  oraz (u nas) ocena zgodności wyjaśnień XAI z ludzkimi zaznaczeniami.

### 1.4 Porównanie zbiorów

| Cecha | SST-2 | SNLI | e-SNLI |
| --- | --- | --- | --- |
| Zadanie | analiza sentymentu | wnioskowanie (NLI) | NLI z wyjaśnieniem |
| Wejście | zdanie lub fraza | para zdań | para zdań |
| Wyjście | etykieta binarna | 3 klasy | etykieta, wyjaśnienie tekstowe, zaznaczenia |
| Rozmiar | ok. 70 tys. (67 349 + 872 + 1 821) | ok. 570 tys. par | ok. 569 tys. par |
| Cel badawczy | rozpoznawanie emocji i kontekstu | rozumienie semantyki i zależności logicznych | ocena interpretowalności i uzasadnień |

---

## 2. Modele

### 2.1 Baseline: TF-IDF + regresja logistyczna

- **TF-IDF:** waga słowa rośnie z jego częstością w dokumencie i maleje z liczbą dokumentów, w których występuje:
  $$\text{tfidf}(t, d) = \text{tf}(t, d) \cdot \log\frac{N}{\text{df}(t)}$$
  (scikit-learn używa wygładzonej wersji i normalizacji L2).
- **Regresja logistyczna:** model liniowy w przestrzeni cech. Dla dwóch klas:
  $$p(y = 1 \mid x) = \sigma(\mathbf{w}^\top \mathbf{x} + b), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$
  a dla wielu klas (NLI) $z_c = \mathbf{w}_c^\top \mathbf{x} + b_c$ i softmax.
- **Dlaczego jest w projekcie:** jest przezroczysty. Wpływ słowa $i$ na logit klasy $c$ wynosi dokładnie $w_{c,i}\, x_i$, więc znamy "prawdziwe" atrybucje i możemy testować na nich IG, LIME i SHAP (sekcja 4).
- **NLI:** cechy premisy i hipotezy tworzymy osobno (konkatenacja dwóch wektorów TF-IDF). Model nie widzi interakcji między zdaniami, więc w praktyce działa głównie jak model samej hipotezy i ma wyraźnie niższą trafność niż dla sentymentu. To oczekiwane.
- **Wariant diagnostyczny:** TF-IDF + regresja logistyczna **tylko na hipotezie** (sekcja 6).

### 2.2 BiLSTM lub CNN na embeddingach

- **BiLSTM:** słowa zamieniane na wektory (embeddingi), dwukierunkowa sieć LSTM czyta tekst w obu kierunkach, ostatnie stany ukryte trafiają do klasyfikatora.
- **CNN:** filtry splotowe przesuwane po sekwencji wyłapują n-gramy, potem max-pooling i klasyfikator.
- **NLI:** para zdań podawana jako jedna sekwencja z separatorem.
- **Dla IG:** całkujemy po warstwie embeddingów. Uwaga praktyczna: IG na LSTM z cuDNN wymaga obejścia (wyłączenie cuDNN albo tryb treningowy bez dropoutu). Jeśli sprawi to kłopot, zamiennikiem jest CNN.

### 2.3 BERT i DistilBERT

Oba należą do rodziny Transformerów. BERT wyznaczył nowy standard dokładności w NLP, a DistilBERT jest jego mniejszą, szybszą wersją.

**BERT** (Devlin i in., Google AI, 2018) bazuje wyłącznie na **enkoderze Transformera** i patrzy na kontekst słowa jednocześnie z lewej i prawej strony we wszystkich warstwach (pełna dwukierunkowość).

```
[Jednokierunkowy]:  Słowo_1  --->  Słowo_2  --->  Słowo_3  --->  Słowo_4
[Dwukierunkowy]:    Słowo_1  <--->  Słowo_2  <--->  Słowo_3  <--->  Słowo_4
```

**Pre-trening (bez nadzoru), dwa zadania:**

1. **MLM** (_Masked Language Modeling_): wybiera się 15% tokenów, które model ma odgadnąć. Z nich 80% zastępuje się `[MASK]`, 10% losowym tokenem, 10% zostawia bez zmian.
2. **NSP** (_Next Sentence Prediction_): czy zdanie B następuje bezpośrednio po zdaniu A (_IsNext_ lub _NotNext_).

**Warianty:** BERT-Base to 12 warstw, 768 wymiarów ukrytych, 12 głowic uwagi, 110 mln parametrów. BERT-Large to 24 warstwy, 1024 wymiary, 16 głowic, 340 mln parametrów.

**DistilBERT** (Sanh i in., Hugging Face, 2019) powstał dla szybszej i tańszej inferencji. Metoda to **destylacja wiedzy**: mniejszy "uczeń" uczy się naśladować rozkład prawdopodobieństwa większego "nauczyciela" (BERT-Base).

```
[Tekst] ---> [ Nauczyciel: BERT-Base ] ---> "miękkie etykiety"
                       |                           |
                       v                           v
              [ Uczeń: DistilBERT ] ---> [ Potrójna funkcja straty ]
```

- **Budowa ucznia:** ta sama struktura co BERT-Base, ale **6 warstw zamiast 12** (inicjalizacja co drugą warstwą nauczyciela). Usunięto NSP, a także embeddingi segmentów i pooler.
- **Potrójna funkcja straty:**
  $$\mathcal{L} = \mathcal{L}_{\text{dist}} + \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\cos}$$
  (w pracy jako ważona suma). Tutaj $\mathcal{L}_{\text{dist}}$ dopasowuje rozkład ucznia do nauczyciela, $\mathcal{L}_{\text{MLM}}$ to zwykła entropia krzyżowa na prawdziwych etykietach MLM, a $\mathcal{L}_{\cos}$ wymusza podobne ułożenie stanów ukrytych (odległość kosinusowa).
- **Temperatura softmaxu $T$:** miękkie etykiety wygładza się wzorem
  $$p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$

| Cecha | BERT-Base | DistilBERT |
| --- | --- | --- |
| Twórca | Google AI (2018) | Hugging Face (2019) |
| Parametry | 110 mln | 66 mln (ok. 40% mniej) |
| Warstwy enkodera | 12 | 6 |
| Szybkość inferencji | 1x | ok. 1,6x (ok. 60% szybciej) |
| Jakość (GLUE) | 100% (odniesienie) | ok. 97% jakości BERT-a |
| Rozmiar na dysku (fp32) | ok. 440 MB | ok. 265 MB |
| NSP | tak | nie |

**Kiedy który:** BERT, gdy liczy się ułamek procenta dokładności i zasoby nie są ograniczeniem. DistilBERT, gdy liczy się czas odpowiedzi, koszt lub sprzęt jest ograniczony.

**Dlaczego DistilBERT w projekcie:**

- Metody LIME i SHAP wymagają setek lub tysięcy przejść przez model na jedno zdanie, więc szybszy model oznacza wykonalne eksperymenty. BERT-Base jest rozszerzeniem, jeśli czas pozwoli.
- Są gotowe checkpointy na Hugging Face (do prototypu).
- **Uwaga do NLI:** DistilBERT nie ma embeddingów segmentów, więc rozróżnia premisę i hipotezę tylko po tokenie `[SEP]` i pozycji. Przy liczeniu $M_H$ trzeba przypisać każdy token do premisy lub hipotezy (np. przez `sequence_ids` z tokenizera).
- **Tokenizacja WordPiece:** słowa dzielone na podsłowa (np. `nie`, `##samow`, `##ity`). Metody dają wagi dla podsłów, a my porównujemy na poziomie słów, stąd agregacja (sekcja 7.1).

---

## 3. Metody wyjaśnialności

Wszystkie cztery należą do XAI i odpowiadają na pytanie, które cechy wejściowe (słowa) wpłynęły najbardziej na decyzję. To metody **lokalne**: wyjaśniają pojedynczą predykcję. Przegląd z linku w temacie (Saleem i in., 2022) dotyczy metod **globalnej** interpretacji (co model "wie" w ogóle), więc w stanie wiedzy omawiamy tę różnicę i uzasadniamy wybór metod lokalnych: lokalne wyjaśnienia da się mierzyć na pojedynczych przykładach metrykami wierności.

### 3.1 Integrated Gradients (IG)

Metoda gradientowa dla głębokich sieci (Sundararajan i in., Google, 2017).

**Zasada:** zamiast gradientu tylko w punkcie $x$ (zawodzi przy nasyceniu aktywacji) wyznaczamy prostą ścieżkę od wejścia odniesienia $x'$ (_baseline_, np. same tokeny `[PAD]`) do $x$ i całkujemy gradienty wyjścia modelu wzdłuż tej ścieżki. Dla $i$-tej cechy:

$$\mathrm{IG}_i(x) = (x_i - x_i') \int_0^1 \frac{\partial F\big(x' + \alpha\,(x - x')\big)}{\partial x_i}\, d\alpha$$

**Aksjomaty i właściwości:**

- **Zupełność** (_completeness_): suma atrybucji jest równa różnicy wyjść,
  $$\sum_i \mathrm{IG}_i(x) = F(x) - F(x')$$
  To daje prosty test poprawności implementacji.
- **Czułość** (_sensitivity_): jeśli zmiana jednej cechy zmienia wyjście, ta cecha dostaje niezerową atrybucję.
- **Niezmienniczość implementacyjna:** dwa funkcjonalnie równoważne modele dają te same atrybucje.
- **Zalety:** uzasadnienie matematyczne, tańsze niż metody próbkujące.
- **Wady:** wymaga dostępu do gradientów, a wynik zależy od wyboru baseline'u.

**W tekście** całkujemy po embeddingach wejściowych, a ważność tokenu to suma atrybucji po wymiarze embeddingu (zachowuje zupełność) albo norma L2.

### 3.2 LIME (Local Interpretable Model-agnostic Explanations)

Ribeiro i in., 2016. Metoda niezależna od architektury (_model-agnostic_), oparta na perturbacjach.

**Idea:** złożony model jest lokalnie dobrze przybliżany prostym modelem zastępczym (_surrogate_, np. regresją liniową). Szukamy

$$\xi(x) = \arg\min_{g \in G}\ \mathcal{L}(F, g, \pi_x) + \Omega(g)$$

gdzie $g$ to prosty model, $\mathcal{L}$ to ważony błąd dopasowania do modelu $F$ w otoczeniu $x$, $\pi_x$ to waga bliskości próbki do $x$, a $\Omega(g)$ karze za złożoność.

**Kroki dla tekstu:**

1. **Perturbacja:** losowe usuwanie słów (maski binarne słów obecnych i nieobecnych).
2. **Ewaluacja:** przepuszczenie wariantów przez model.
3. **Ważenie:** większa waga dla próbek bliższych oryginałowi.
4. **Model zastępczy:** regresja liniowa na zważonych próbkach, jej współczynniki to ważności słów.

- **Zalety:** działa z każdym modelem, intuicyjne wyniki.
- **Wady:** koszt (domyślnie 5000 próbek w bibliotece `lime`) i niestabilność stochastyczna, czyli różne uruchomienia dają nieco różne wyniki.

### 3.3 SHAP (SHapley Additive exPlanations)

Lundberg i Lee, 2017. Metoda z kooperacyjnej teorii gier.

**Idea:** słowa to **gracze**, a odchylenie predykcji od wartości bazowej to **wygrana**. Wartość Shapleya słowa $i$ to jego średni wkład marginalny po wszystkich koalicjach pozostałych słów:

$$\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!\,\big(|N| - |S| - 1\big)!}{|N|!}\Big[v(S \cup \{i\}) - v(S)\Big]$$

gdzie $N$ to zbiór wszystkich słów, a $v(S)$ to wyjście modelu, gdy widoczne są tylko słowa z $S$ (reszta zamaskowana).

**Właściwości (jedyne rozwiązanie spełniające je łącznie):**

1. **Lokalna dokładność** (_local accuracy_ / efficiency): $\sum_i \phi_i = F(x) - v(\emptyset)$.
2. **Brak wpływu** (_missingness_): cecha nieobecna ma atrybucję zero.
3. **Spójność** (_consistency_): jeśli model zmieni się tak, że wkład cechy rośnie, jej wartość SHAP nie maleje.

- **Zalety:** najlepsze podstawy teoretyczne, porównywalność wyników.
- **Wady:** dokładne obliczenie wymaga $2^{|N|}$ koalicji, więc stosuje się aproksymacje (KernelSHAP, PartitionSHAP). Stąd stosowanie SHAP na mniejszym podzbiorze testowym (np. 200-300 przykładów).

### 3.4 Attention rollout

Abnar i Zuidema, 2020. Technika wyłącznie dla Transformerów, oparta na macierzach uwagi.

**Motywacja:** w wielowarstwowym modelu waga uwagi z ostatniej warstwy nie pokazuje pełnego przepływu informacji, bo każda warstwa miesza reprezentacje poprzednich i są połączenia rezydualne.

**Zasada:** uwagę uśrednioną po głowicach uzupełniamy o połączenie rezydualne i mnożymy przez siebie macierze z kolejnych warstw:

$$\hat{A}_l = 0{,}5\,A_l + 0{,}5\,I, \qquad R_l = \hat{A}_l\, R_{l-1}, \qquad R_0 = I$$

Ważność $i$-tego tokenu to wartość z wiersza `[CLS]` ostatniej macierzy, $a_i = R_L[\text{CLS}, i]$.

- **Zalety:** bardzo tania (mnożenie macierzy z jednego przejścia w przód), uwzględnia wiele warstw i połączenia rezydualne.
- **Wady:** pomija wektory wartości (_value vectors_) i gradienty. Pokazuje, dokąd płynęła uwaga, ale nie jak wpłynęła na klasyfikację, i nie niesie znaku (zawsze nieujemna). Dyskusja "czy uwaga to wyjaśnienie" (Jain i Wallace, Wiegreffe i Pinter) każe traktować ją ostrożnie, więc spodziewamy się, że wypadnie słabiej.

### 3.5 Porównanie metod

| Cecha | Integrated Gradients | LIME | SHAP | Attention rollout |
| --- | --- | --- | --- | --- |
| Dostęp do modelu | gradienty | czarna skrzynka | czarna skrzynka lub dedykowana | wagi uwagi |
| Fundament | rachunek różniczkowy | lokalna aproksymacja liniowa | teoria gier (Shapley) | przepływ uwagi w Transformerze |
| Koszt | średni (ok. 50-100 kroków) | wysoki (setki do tysięcy próbek) | bardzo wysoki (aproksymacja) | bardzo niski |
| Główna zaleta | zupełność | uniwersalność i prostota | spójność i gwarancje | zero ponownej ewaluacji modelu |
| Główna słabość | wrażliwość na baseline | niestabilność stochastyczna | czas przy długich tekstach | brak gradientów i znaku wpływu |

---

## 4. Punkty odniesienia i testy poprawności

To proste techniki, które służą jako **punkty odniesienia** (żeby ocenić, czy droższa metoda jest warta kosztu) oraz **testy poprawności** (_sanity checks_).

### 4.1 Ważności losowe

- **Co to jest:** przypisanie słowom losowych atrybucji (np. z rozkładu jednostajnego). Metoda XAI jest wartościowa tylko wtedy, gdy wyraźnie bije losowość w metrykach wierności (dolna granica). Jeśli nie bije, coś jest nie tak.
- **Nie mylić** z testem randomizacji parametrów modelu (Adebayo i in., 2018, "Sanity Checks for Saliency Maps"). Wykazano tam na obrazach, że część metod daje podobne mapy dla modelu wytrenowanego i losowego, czyli nie zależy od modelu. W projekcie używamy ważności losowych jako baseline'u w comp i suff.

### 4.2 Occlusion (leave-one-out)

Metoda perturbacyjna: zasłaniamy po jednym słowie (zastępujemy `[MASK]`, `[PAD]` lub usuwamy) i patrzymy na spadek wyjścia:

$$\text{Importance}_i = F(x) - F\big(x_{\setminus i}\big)$$

gdzie $x_{\setminus i}$ to wejście bez $i$-tego słowa.

- **Zaleta:** bezpośrednio odpowiada na pytanie "co się stanie, gdy to słowo zniknie".
- **Wada:** próbki spoza rozkładu treningowego (OOD), bo zdanie po usunięciu słowa bywa nienaturalne. Model reaguje wtedy na nienaturalność, a nie na brak informacji.

### 4.3 Gradient x wejście

Shrikumar i in., 2016. Rozszerzenie map gradientowych. Sam gradient pokazuje czułość na małą zmianę, ale ignoruje wartość cechy, więc mnożymy przez nią:

$$A_i(x) = x_i \cdot \frac{\partial F(x)}{\partial x_i}$$

Dla tekstu $x_i$ to wektor embeddingu słowa, a atrybucja to iloczyn skalarny embeddingu z jego gradientem:

$$A_i = \mathbf{e}_i^\top \nabla_{\mathbf{e}_i} F(x)$$

- Bardzo szybka (jedno przejście wstecz).
- Cierpi na nasycenie: gdy aktywacja jest płaska (ReLU, sigmoid), gradient wynosi 0 mimo istotnej cechy.
- Jest szczególnym przypadkiem IG: jeden krok w punkcie końcowym ścieżki i baseline zerowy.

### 4.4 Model liniowy jako punkt odniesienia

Dla modelu liniowego

$$F(x) = \sum_{i=1}^{n} w_i x_i + b$$

wkład $i$-tej cechy znamy dokładnie. Względem baseline'u $x'$:

$$\text{Atrybucja}_i = w_i\,(x_i - x_i')$$

- **Gradient x wejście** daje $w_i x_i$, bo $\partial F / \partial x_i = w_i$. To dokładna atrybucja przy baseline'ie zerowym.
- **IG** zachowuje tę własność (aksjomat liniowości): dla modelu liniowego wynik to dokładnie $w_i (x_i - x_i')$.
- **Użycie w projekcie:** baseline TF-IDF + regresja logistyczna ma znane atrybucje, więc sprawdzamy, czy IG, LIME i SHAP je odtwarzają (korelacja rang). Uwaga: liniowy jest **logit** ($z_c$), a nie prawdopodobieństwo, więc "prawdziwe" atrybucje porównujemy w przestrzeni logitów.

| Technika | Typ | Rola | Zaleta i słabość |
| --- | --- | --- | --- |
| Ważności losowe | kontrolna | czy metoda bije losowość | wykrywa wadliwe metody |
| Occlusion | perturbacyjna | spadek predykcji po usunięciu słowa | prosta, ale podatna na OOD |
| Gradient x wejście | gradientowa | szybkie przybliżenie wkładu | błyskawiczna, podatna na nasycenie |
| Model liniowy | wzorzec teoretyczny | znane atrybucje do testów | pozwala testować poprawność implementacji |

---

## 5. Metryki oceny wyjaśnień

Dwa różne pojęcia:

- **Wierność** (_faithfulness_): jak dokładnie wyjaśnienie odzwierciedla to, co faktycznie robi model.
- **Wiarygodność** (_plausibility_): jak przekonujące i zgodne z ludzką logiką wydaje się wyjaśnienie. Wyjaśnienie może być wiarygodne, a niewierne.

Rdzeniem projektu jest wierność.

### 5.1 Comprehensiveness i sufficiency (ERASER)

Dla $k$% najważniejszych słów $r_k$ i przewidzianej klasy $\hat{y}$:

$$\text{comp}_k = p(\hat{y} \mid x) - p\big(\hat{y} \mid x \setminus r_k\big)$$

$$\text{suff}_k = p(\hat{y} \mid x) - p\big(\hat{y} \mid r_k\big)$$

- **Comprehensiveness** (kompletność): spadek pewności po **usunięciu** słów uznanych za ważne. Im większy, tym lepiej (te słowa naprawdę były kluczowe).
- **Sufficiency** (wystarczalność): spadek pewności, gdy **zostawiamy tylko** te słowa. Im bliższy zeru, tym lepiej (same wystarczają do tej samej decyzji).

**Uśrednienie po $k$** (w literaturze to AOPC):

$$\text{comp} = \frac{1}{|K|}\sum_{k \in K} \text{comp}_k, \qquad K = \{1, 5, 10, 20, 50\}\%$$

Analogicznie dla suff. Wynik porównujemy z ważnościami losowymi.

### 5.2 Strategie usuwania słów

Wynik zależy od tego, jak "usuwamy", więc stosujemy dwie strategie i raportujemy obie:

| Strategia | Zaleta | Wada |
| --- | --- | --- |
| zastąpienie tokenem `[MASK]` | zachowuje długość i pozycje | sztuczne sekwencje, których model może nie lubić |
| usunięcie tokenu | brak sztucznych masek | skraca zdanie i psuje składnię (OOD) |

Dla modelu TF-IDF "usunięcie" oznacza wyzerowanie cechy, więc problem OOD jest tam znikomy. Dodatkowo LIME i SHAP same opierają się na maskowaniu słów, więc metryki oparte na usuwaniu mogą je faworyzować. Warto to omówić w dyskusji wyników.

### 5.3 Przedziały ufności (bootstrap)

Średnia metryki z kilkuset przykładów jest niepewna, więc podajemy przedział ufności:

- losujemy ze zwracaniem $B = 1000$ prób z zbioru testowego i liczymy średnią w każdej,
- 95% przedział to percentyle 2,5 i 97,5 z tych średnich.

**Porównanie dwóch metod:** nienakładanie się przedziałów jest warunkiem wystarczającym, ale zbyt ostrożnym. Lepsza jest **sparowana** wersja: dla każdego przykładu $j$ liczymy różnicę $\Delta_j = \text{comp}_j^{(A)} - \text{comp}_j^{(B)}$ i bootstrapujemy średnią różnic. Jeśli przedział nie zawiera 0, różnica jest istotna.

### 5.4 Zgodność z ludzkimi zaznaczeniami (dodatek, e-SNLI)

Ludzkie zaznaczenia to maska referencyjna $R$, a $k$% najważniejszych słów metody XAI to maska przewidywana $E$:

$$\text{Precision} = \frac{|E \cap R|}{|E|}, \qquad \text{Recall} = \frac{|E \cap R|}{|R|}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

$$\text{IoU} = \frac{|E \cap R|}{|E \cup R|}$$

Dla ciągłych ważności (bez progu $k$%) liczy się pole pod krzywą ROC lub PR, traktując słowa zaznaczone przez ludzi jako klasę pozytywną. W projekcie używamy też precision@k.

**Uwaga:** ludzie nie zgadzają się w pełni ze sobą (w walidacji i teście są 3 adnotacje), więc zgodność między annotatorami jest naturalną górną granicą. Dodatek jest realizowany tylko wtedy, gdy zaznaczone słowa są faktycznie dostępne w wersji e-SNLI, z której korzystamy.

### 5.5 Podsumowanie wymiarów oceny

| Wymiar | Metryka lub metoda | Cel |
| --- | --- | --- |
| Wierność | comprehensiveness, sufficiency | czy wyjaśnienie opisuje działanie modelu |
| Wiarygodność | F1, IoU, precision@k (e-SNLI) | czy jest zgodne z logiką człowieka |
| Rygor statystyczny | bootstrap, 95% przedziały ufności | czy różnice nie są szumem |
| Diagnoza danych | baseline tylko na hipotezie, $M_H$ | wykrycie skrótów i artefaktów |

---

## 6. Analiza artefaktów hipotezy w SNLI

### 6.1 Zjawisko

Hipotezy pisali ludzie, którzy nieświadomie stosowali schematy:

- **Sprzeczność:** słowa przeczące (_not_, _no_, _nobody_, _never_) oraz słowa typu _sleeping_ czy _cat_.
- **Wynikanie:** pojęcia ogólne (zamiana _dog_ na _animal_, _man_ na _person_) i krótkie zdania.
- **Neutralność:** przymiotniki, doprecyzowania, cele i przyczyny.

**Klasyfikator "tylko hipoteza"** (_hypothesis-only_), który w ogóle nie widzi premisy, osiąga na SNLI ok. 67% (Gururangan i in., 2018) do ok. 69% (Poliak i in., 2018), przy poziomie losowym 33%. Pełne modele mogą więc częściowo polegać na samej hipotezie.

### 6.2 Udział hipotezy w wyjaśnieniu ($M_H$)

Dla wyjaśnienia z ważnościami słów $a_i$ (bez tokenów specjalnych `[CLS]`, `[SEP]`, `[PAD]`):

$$M_H = \frac{\sum_{i \in H} |a_i|}{\sum_{i \in H \cup P} |a_i|}$$

Hipoteza jest zwykle krótsza od przesłanki (w SNLI średnio kilka słów mniej), więc surowy udział myli. Dlatego dodatkowo liczymy średnią ważność na słowo osobno dla $H$ i $P$:

$$\bar{a}_H = \frac{1}{|H|}\sum_{i \in H} |a_i|, \qquad \bar{a}_P = \frac{1}{|P|}\sum_{i \in P} |a_i|$$

i ewentualnie udział znormalizowany na długość:

$$\tilde{M}_H = \frac{\bar{a}_H}{\bar{a}_H + \bar{a}_P}$$

**Ostrzeżenie:** hipoteza legalnie niesie dużo informacji (to ją oceniamy względem przesłanki), więc wysokie $M_H$ samo niczego nie dowodzi. Stąd test interwencyjny.

### 6.3 Test interwencyjny

```
[Oryginał]    Przesłanka P  + Hipoteza H  --->  predykcja ŷ
[Interwencja] Przesłanka P' + Hipoteza H  --->  predykcja ŷ'   (czy ŷ' = ŷ ?)
              (losowa, z innego przykładu)
```

1. Podmieniamy prawdziwą przesłankę $P$ na losową $P'$ z innego przykładu.
2. Jeśli predykcja się **nie zmienia**, model w tym przykładzie jest niewrażliwy na przesłankę (zachowuje się jak model samej hipotezy).
3. **AUROC:** sprawdzamy, na ile $M_H$ przewiduje, że model zignoruje podmianę. Wartość 0,5 oznacza brak związku, wartość bliska 1 oznacza, że $M_H$ dobrze wskazuje przykłady zależne od hipotezy.

**Ważne zastrzeżenie (do uwzględnienia w projekcie):** losowa przesłanka opisuje zwykle inną scenę, a w SNLI hipoteza o innej scenie to najczęściej sprzeczność lub neutralność. Dlatego:

- dla przykładów z etykietą **wynikanie** dobry model powinien zmienić predykcję, więc "brak zmiany" jest czystym sygnałem ignorowania przesłanki,
- dla etykiet **sprzeczność** i **neutralność** "brak zmiany" może być zupełnie poprawnym zachowaniem modelu.

Dlatego test analizujemy **osobno dla każdej etykiety** (najczystszy dla wynikania) i dodatkowo stosujemy ciągłą miarę wrażliwości na przesłankę, uśrednioną po $R$ losowych przesłankach:

$$\Delta_{\text{prem}} = p(\hat{y} \mid P, H) - \frac{1}{R}\sum_{r=1}^{R} p(\hat{y} \mid P'_r, H)$$

Niski $\Delta_{\text{prem}}$ oznacza niską wrażliwość na przesłankę.

### 6.4 Pozostałe elementy analizy

- **Baseline tylko na hipotezie:** różnica trafności względem pełnych modeli mówi, ile daje przesłanka. Jego najsilniejsze współczynniki to znane artefakty, które porównujemy z najważniejszymi słowami hipotezy w wyjaśnieniach (korelacja rang, nakładanie się top-$k$).
- **Podział na przykłady łatwe i trudne:** według pewności baseline'u tylko na hipotezie. Porównujemy trafność modeli i $M_H$ w obu grupach. Spodziewamy się niższej trafności i niższego $M_H$ na trudnych przykładach.
- **Punkt kontrolny:** baseline NLI z osobnymi cechami powinien być niemal niewrażliwy na przesłankę.
- **Obsługa pary w metodach perturbacyjnych:** żeby w ogóle mierzyć $M_H$, LIME i SHAP muszą perturbować oba zdania. Gdyby perturbowały tylko hipotezę, to $M_P = 0$ z konstrukcji. Dlatego domyślnie perturbujemy oba zdania, a perturbację samej hipotezy traktujemy jako ablację.
- **Ostrożność wniosków:** mówimy o "zależności od hipotezy", nie o "oszukiwaniu" modelu.

---

## 7. Ablacje

Badania ablacyjne sprawdzają, jak wybory konstrukcyjne wpływają na stabilność, wierność i jakość atrybucji. **Uwaga:** poniższe "oczekiwania" pochodzą z literatury i intuicji, a wnioski w projekcie wyciągamy dopiero z własnych eksperymentów.

### 7.1 Agregacja ważności z podsłów do słów

Dla słowa $W$ złożonego z podsłów $t_1, \dots, t_k$ o ważnościach $A(t_j)$:

| Sposób | Wzór | Właściwości |
| --- | --- | --- |
| suma | $A(W) = \sum_{j=1}^{k} A(t_j)$ | zachowuje zupełność (IG, SHAP), ale długie słowa kumulują wagę |
| średnia | $A(W) = \frac{1}{k}\sum_{j=1}^{k} A(t_j)$ | normalizuje długość słowa, ale łamie zupełność |
| maksimum lub norma | $A(W) = \max_j \lvert A(t_j) \rvert$ lub $\lVert A \rVert_2$ | wychwytuje najsilniejszy sygnał, ale traci znak wpływu |

**Oczekiwanie:** do metryk wierności suma, do prezentacji wizualnej średnia lub norma. LIME działa od razu na słowach, więc agregacji nie potrzebuje.

### 7.2 Baseline w Integrated Gradients

- **Wektor zerowy:** zwykle nie leży na rozmaitości embeddingów, więc może wnosić nieoczekiwaną informację.
- **Token neutralny** (`[PAD]`, `[UNK]`, `[MASK]`): w BERT-cie ma wyuczony, niezerowy embedding i własne bias-y pozycyjne, więc nie jest w pełni neutralny. Standardem w przykładach Captum jest `[PAD]` dla wszystkich tokenów poza `[CLS]` i `[SEP]`.
- **Średni embedding:** uśredniony wektor ze słownika lub korpusu, "przeciętne słowo".
- **Zespół baseline'ów** (podobnie do Expected Gradients): średnia IG po wielu losowych baseline'ach.

**Oczekiwanie:** nie ma jednego idealnego baseline'u, a bardziej stabilne mogą być średni embedding i zespół. To hipoteza do sprawdzenia, nie wynik.

### 7.3 Wyjście modelu: logit czy prawdopodobieństwo

$$F(x) = z_c \qquad \text{albo} \qquad F(x) = p_c = \frac{e^{z_c}}{\sum_k e^{z_k}}$$

- **Nasycenie softmaxu:** gdy model jest bardzo pewny ($p_c \approx 1$), pochodna
  $$\frac{\partial p_c}{\partial z_c} = p_c\,(1 - p_c) \to 0$$
  więc gradienty znikają i klasyczny gradient (oraz IG przy małej liczbie kroków) przydziela słowom ważność bliską zeru mimo ich wpływu.
- **Interakcje międzyklasowe:** softmax normalizuje po klasach, a $\partial p_c / \partial z_k = -p_c\, p_k$ dla $k \ne c$, więc $p_c$ zależy też od spadku poparcia dla innych klas, co wnosi szum.
- **Logity** są bardziej liniowe i lepiej pasują do założeń IG.

**Oczekiwanie:** do atrybucji gradientowych lepsze są logity. Metryki comp i suff liczymy jednak na prawdopodobieństwie, więc porównujemy oba warianty.

### 7.4 Liczba kroków całkowania w IG

Całkę aproksymujemy sumą Riemanna (lub kwadraturą Gaussa-Legendre'a, domyślną w Captum) na $m$ krokach:

$$\mathrm{IG}_i^{\text{approx}}(x) = (x_i - x_i') \cdot \frac{1}{m}\sum_{k=1}^{m} \frac{\partial F\big(x' + \tfrac{k}{m}(x - x')\big)}{\partial x_i}$$

Błąd aproksymacji mierzymy aksjomatem zupełności:

$$\delta = \Big|\,\big(F(x) - F(x')\big) - \sum_i \mathrm{IG}_i^{\text{approx}}(x)\,\Big|$$

(w Captum to `convergence_delta`). Wygodnie podawać go jako błąd względny $\delta / |F(x) - F(x')|$.

| Liczba kroków $m$ | Błąd (orientacyjnie) | Koszt | Zastosowanie |
| --- | --- | --- | --- |
| 10-20 | wysoki | niski | szybkie testy, prototyp |
| 50-100 | niski | średni | standard badawczy |
| 300-500 i więcej | bardzo niski | wysoki | rygorystyczne testy |

Wartości w tabeli są orientacyjne. W projekcie zmierzymy $\delta(m)$ i narysujemy wykres. Koszt to $m$ przejść w przód i w tył przez model na jeden przykład.

---

## 8. Jak to składa się w metodologię projektu

| Pytanie                                   | Co robimy                                                                                      | Jak oceniamy                                                                     |
| ----------------------------------------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| Q1: która metoda jest najbardziej wierna? | IG, LIME, SHAP, attention rollout oraz punkty odniesienia na trzech modelach i dwóch zadaniach | comp i suff przy dwóch strategiach usuwania, bootstrap, porównanie z losowością  |
| Q2: czy implementacje są poprawne?        | własny IG obok Captum, testy na modelu liniowym                                                | zupełność ($\delta$), zgodność z Captum, odtwarzanie atrybucji liniowych         |
| Q3: czy $M_H$ ujawnia artefakty hipotezy? | $M_H$, baseline tylko na hipotezie, podmiana przesłanki                                        | AUROC osobno dla każdej etykiety, $\Delta_{\text{prem}}$, podział łatwe i trudne |

Kolejność prac w harmonogramie: najpierw dane i modele bazowe (z baseline'em tylko na hipotezie), potem transformer, metody i testy poprawności, potem pełne eksperymenty z analizą artefaktów i ablacjami, na końcu dokumentacja i demo.

---

## 9. Możliwe pytania na prezentacji i krótkie odpowiedzi

- **Dlaczego metody lokalne, skoro przegląd w temacie dotyczy globalnych?** Wyjaśniamy pojedyncze decyzje i potrafimy je mierzyć metrykami wierności na przykładach. Różnicę omawiamy w stanie wiedzy.
- **Dlaczego SST-2, a nie IMDB?** Krótkie zdania, więc LIME i SHAP są wykonalne. W IMDB teksty bywają dłuższe niż 512 tokenów.
- **Dlaczego DistilBERT?** Szybszy (ok. 1,6x), a LIME i SHAP wymagają bardzo wielu przejść przez model. BERT-Base jako rozszerzenie.
- **Czym różni się wierność od wiarygodności?** Wierność: czy wyjaśnienie opisuje model. Wiarygodność: czy podoba się człowiekowi. Rdzeniem jest wierność, wiarygodność tylko jako dodatek na e-SNLI.
- **Po co własna implementacja IG?** Żeby znać zasady działania metody i sprawdzić implementację testem zupełności oraz porównaniem z Captum.
- **Co jest nowego w projekcie?** Oprócz porównania metod: sprawdzenie, czy wyjaśnienia wykrywają zależność modelu NLI od samej hipotezy, potwierdzone niezależnym testem interwencyjnym.
- **Co jeśli wersja e-SNLI nie ma zaznaczonych słów?** Dodatek zmieniamy na stabilność wyjaśnień (decyzja w Etapie 1).
- **Dlaczego bez polskiego?** Ograniczenie zakresu (inny tokenizer i model). Może być kontynuacją w kolejnym semestrze.
- **Czy metryki oparte na usuwaniu słów są uczciwe?** Mają znane wady (dane spoza rozkładu, faworyzowanie metod opartych na maskowaniu), więc używamy dwóch strategii usuwania, losowego punktu odniesienia i omawiamy ograniczenia.

---

## 10. Do zweryfikowania przed prezentacją

Poniższe rzeczy zapisałem na podstawie wiedzy ogólnej i trzeba je sprawdzić w źródłach, zanim podasz je jako fakty:

- liczby walidacji SNLI (ile par walidowano, jaki odsetek ma etykietę większościową, zgodność annotatorów) w artykule Bowmana i in. (2015),
- dokładne liczebności e-SNLI (wyjaśnień i par) w artykule Camburu i in. (2018) oraz na karcie zbioru,
- czy wersja e-SNLI w Hugging Face zawiera zaznaczone słowa, czy tylko wyjaśnienia tekstowe (zaznaczenia mogą być tylko w oryginalnym repozytorium),
- że etykiety testowe SST-2 w GLUE są ukryte (wtedy test to zbiór walidacyjny),
- dokładności klasyfikatora tylko na hipotezie: 67% (Gururangan i in.) i 69% (Poliak i in.),
- rozmiar DistilBERT na dysku i dokładne wartości 40% / 60% / 97% w artykule Sanha i in.,
- wartości orientacyjne w tabeli z liczbą kroków IG (zmierzymy sami w Etapie 2).