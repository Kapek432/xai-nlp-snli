# [Sanh i in., 2019] DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter

**Link:** https://arxiv.org/abs/1910.01108 (PDF: https://arxiv.org/pdf/1910.01108), EMC^2 (5. edycja) przy NeurIPS 2019 (informacja z nagłówka pobranego tekstu, który jest wersją v4 z 1 marca 2020)  
**Data czytania:** 2026-10-11  
**Status:** przeczytany dokładnie (cały tekst główny, tabele 1-4, bibliografia). Rysunku 1 (liczby parametrów modeli) nie widziałem, znam go tylko z podpisu. Tekst pochodzi z automatycznej konwersji PDF, więc znaku we wzorze na $L_{ce}$ nie mogę zweryfikować (patrz Metoda). Nie czytałem kodu treningowego ani karty modelu, więc parametrów, których praca nie podaje, nie uzupełniam. Liczby oznaczone jako „obliczenia własne" policzyłem z tabel pracy.  
**Grupa tematyczna:** model

---

## Problem i teza

Duże modele językowe pretrenowane na ogromnych korpusach są kosztowne w trenowaniu i trudne do uruchomienia na urządzeniach z ograniczonymi zasobami. Autorzy pokazują, że destylację wiedzy można zastosować już na etapie **pretrenowania** (a nie tylko dla modelu pod jedno zadanie), dzięki czemu powstaje ogólny, mniejszy model, który po fine-tuningu radzi sobie na wielu zadaniach. Deklarują model o 40% mniejszy, o 60% szybszy i zachowujący ok. 97% jakości BERT-base na GLUE. To praca inżynieryjno-empiryczna o kompresji modelu, nie o interpretowalności.

## Metoda

- **Student:** ta sama ogólna architektura co BERT, z usuniętymi **token-type embeddings** i **poolerem**, a liczba warstw zmniejszona dwukrotnie. Rozmiar ukryty nie jest zmieniany (autorzy argumentują, że dla stałej liczby parametrów liczba warstw wpływa na wydajność obliczeń bardziej niż wymiar ukryty). Liczby warstw w tekście nie podano wprost, wynika z „o połowę" względem BERT-base (12 warstw, z mojej wiedzy, do sprawdzenia w konfiguracji modelu).
- **Inicjalizacja:** student jest inicjalizowany wagami nauczyciela, biorąc co drugą warstwę (możliwe dzięki wspólnemu wymiarowi ukrytemu).
- **Funkcja straty (trzy składniki):**
    - destylacja na miękkich prawdopodobieństwach nauczyciela, $L_{ce} = -\sum_i t_i \log s_i$, gdzie $t_i$ i $s_i$ to prawdopodobieństwa nauczyciela i studenta. W pobranym tekście przed sumą nie widać minusa, co zapewne jest artefaktem konwersji (standardowa entropia krzyżowa ma minus), więc zapis jest mój,
    - softmax z temperaturą: $$p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}$$ z tą samą $T$ dla nauczyciela i studenta w trenowaniu oraz $T = 1$ w inferencji,
    - strata maskowanego modelowania języka $L_{mlm}$,
    - strata cosinusowa $L_{cos}$, która wyrównuje **kierunki** wektorów stanów ukrytych studenta i nauczyciela.
- Całość to liniowa kombinacja składników. **Wartości wag, wartość $T$ oraz to, których warstw dotyczy $L_{cos}$, nie są podane w tekście.**
- **Trening:** zalecenia z RoBERTa (bardzo duże batche do 4 tys. przykładów przez akumulację gradientu, dynamiczne maskowanie, bez zadania NSP). Korpus: angielska Wikipedia i Toronto Book Corpus (jak w oryginalnym BERT). Sprzęt: 8 GPU V100 16 GB, ok. 90 godzin. Dla porównania autorzy podają, że RoBERTa wymagała 1 doby na 1024 GPU V100 32 GB.
- **Wariant D:** drugi krok destylacji podczas fine-tuningu (SQuAD), z nauczycielem już douczonym na zadaniu.

## Dane i konfiguracja eksperymentów

- **GLUE** (9 zbiorów), wyniki na zbiorach deweloperskich, bez ensemblingu i uczenia wielozadaniowego. Baseline: ELMo z dwoma BiLSTM (liczony przez jiant). Wyniki BERT-base i DistilBERT to **mediany z 5 uruchomień z różnymi ziarnami** (podpis Tab. 1). Wynik zbiorczy to średnia z zadań.
- **IMDb** (trafność na zbiorze testowym) i **SQuAD v1.1** (EM/F1 na zbiorze deweloperskim).
- **Szybkość:** pełny przebieg po zbiorze deweloperskim STS-B, CPU Intel Xeon E5-2690 v3, batch 1. Dodatkowo test na urządzeniu mobilnym (iPhone 7 Plus, model do QA).
- **Ablacja:** wpływ składników straty i inicjalizacji na wynik zbiorczy GLUE.

## Wyniki i wnioski

Fragment Tab. 1 (GLUE, zbiory deweloperskie) pod kątem zadań bliskich naszemu projektowi:

|Model|Wynik zbiorczy|SST-2|MNLI|QNLI|RTE|
|---|---|---|---|---|---|
|ELMo|68,7|91,5|68,6|71,1|53,4|
|BERT-base|79,5|92,7|86,7|91,8|69,3|
|DistilBERT|77,0|91,3|82,2|89,2|59,9|

- **Jakość:** wynik zbiorczy 77,0 vs 79,5 daje ok. 96,9% (obliczenia własne), stąd „97%". Strata jest nierówna: SST-2 -1,4 pkt, MNLI -4,5, CoLA -5,0, RTE -9,4 (obliczenia własne z Tab. 1), więc „97%" to średnia ukrywająca zróżnicowanie.
- **IMDb:** 92,82 vs 93,46 (różnica 0,64 pkt).
- **SQuAD v1.1 (dev, EM/F1):** 77,7/85,8 vs 81,2/88,5, czyli -3,5 EM i -2,7 F1 (obliczenia własne). Wariant D z dodatkową destylacją: 79,1/86,9 (Tab. 2).
- **Rozmiar i czas (Tab. 3):** ELMo 180 mln parametrów i 895 s, BERT-base 110 mln i 668 s, DistilBERT 66 mln i 410 s. Parametry: 66/110 = 0,6, czyli 40% mniej. Czas: 668/410 to ok. 1,63 raza szybciej, czyli czas krótszy o ok. 39% (obliczenia własne). Sformułowanie „60% szybszy" oznacza więc przyspieszenie 1,6x, a nie skrócenie czasu o 60%.
- **Na urządzeniu:** DistilBERT jest o 71% szybszy niż BERT-base w aplikacji QA na iPhone 7 Plus (bez tokenizacji), a model waży 207 MB.
- **Ablacja (Tab. 4, zmiana wyniku zbiorczego GLUE względem pełnej straty z inicjalizacją z nauczyciela):** bez $L_{ce}$ -2,96, bez $L_{cos}$ -1,46, bez $L_{mlm}$ -0,31, losowa inicjalizacja zamiast wag nauczyciela -3,69. Odczytuję zapis w tabeli tak, że symbol ∅ oznacza usunięty składnik, co zgadza się z wnioskiem autorów, że $L_{mlm}$ ma mały wpływ, a dwie straty destylacyjne dużo.
- **Wniosek autorów:** ogólny model pretrenowany przez destylację jest dobrą opcją dla zastosowań brzegowych, a wszystkie składniki trójkomponentowej straty i inicjalizacja z nauczyciela się opłacają.

## Ograniczenia

- **Brak hiperparametrów:** praca nie podaje wartości $T$, wag składników straty, tempa uczenia ani zakresu warstw dla $L_{cos}$. Odtworzenie wyniku z samego tekstu nie jest możliwe, potrzebny jest kod autorów (deklarują jego publikację w bibliotece Transformers).
- **Rygor statystyczny:** wyniki GLUE tylko na zbiorach deweloperskich, mediany z 5 ziaren tylko w Tab. 1, brak przedziałów ufności i testów istotności. Nie wiadomo, ile uruchomień stoi za ablacją i za IMDb/SQuAD.
- **Pomiar szybkości:** jeden zbiór (STS-B), CPU, batch 1, jedna maszyna. Brak pomiarów na GPU i dla większych batchy.
- **Koszt pretrenowania:** porównanie z RoBERTa to porównanie sprzętu i czasu, nie energii. Koszt wytrenowania nauczyciela nie jest wliczony (moja uwaga, praca tego nie dyskutuje). Orientacyjnie 8 x 90 h = 720 GPU-godzin vs 1024 x 24 h = 24 576 GPU-godzin (obliczenia własne, pomijają różnicę 16 GB vs 32 GB). Motywacja środowiskowa (Schwartz, Strubell) nie jest poparta pomiarem zużycia energii.
- **Niespójności tekstu z tabelami w pobranej wersji (v4):**
    - tekst mówi o „do 19 punktów" przewagi nad ELMo na STS-B, a Tab. 1 daje 16,5 (86,9 vs 70,4),
    - tekst twierdzi, że DistilBERT jest „zawsze na poziomie lub lepszy" od ELMo, a na SST-2 jest o 0,2 pkt niżej (91,3 vs 91,5),
    - tekst podaje różnicę do BERT na SQuAD „3,9 pkt", a tabela daje 3,5 EM i 2,7 F1,
    - dla wariantu D tekst podaje 79,8 F1 i 70,4 EM, a Tab. 2 ma 79,1/86,9, więc liczby się wykluczają,
    - wynik zbiorczy BERT-base w Tab. 1 to 79,5, a średnia z podanych wyników zadań to ok. 79,7 (obliczenia własne; dla DistilBERT i ELMo średnie się zgadzają),
    - podpis Tab. 3 nazywa STS-B „sentiment analysis", a to zadanie podobieństwa semantycznego (z mojej wiedzy). Liczby cytować z tabel, nie z tekstu.
- **Zakres:** tylko angielski, brak analizy uprzedzeń i robustności, brak jakichkolwiek badań interpretowalności lub zachowania wyjaśnień distillowanego modelu. Praca nie sprawdza, czy student dziedziczy od nauczyciela sposób rozwiązywania zadania (np. reliance na artefakty), tylko trafność.
- **Czego praca nie opisuje:** nie ma mowy o dopasowywaniu macierzy attention nauczyciela (straty dotyczą wyjść i stanów ukrytych), więc o strukturze attention studenta nic z niej nie wynika.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [x] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Opis modelu do dokumentacji:** DistilBERT to transformer z naszego planu. Do opisu modeli wystarczą: pochodzenie (destylacja z BERT-base na etapie pretrenowania), 66 mln parametrów (40% mniej), usunięte token-type embeddings i pooler, połowa warstw. Podawać jako dane z pracy, a nie jako nasze pomiary.
- **Punkt odniesienia dla trafności:** mediana z 5 uruchomień dla SST-2 to 91,3 (dev), dla MNLI 82,2 (dev). Nasz fine-tuning na SST-2 powinien dać wynik zbliżony (porównywać z deweloperskim zbiorem SST-2, nie z podzbiorem 500-1000 do wyjaśnień). Duże odchylenie sygnalizuje błąd w trenowaniu. Dla SNLI w pracy nie ma odniesienia (MNLI to inny zbiór), więc nie porównywać wprost.
- **Brak token-type embeddings a obsługa pary zdań (decyzja metodologiczna z Etapu 2):** w DistilBERT przesłankę i hipotezę rozróżnia tylko token [SEP] i pozycja. W praktyce tokenizer może nie zwracać `token_type_ids` (z pamięci, do sprawdzenia w dokumentacji Hugging Face). Dla udziału hipotezy $M_H$ (wzór 2 w Harmonogramie) przynależność tokenów do H i P trzeba więc wyznaczać z pozycji względem [SEP] (np. przez identyfikatory sekwencji z tokenizera), a nie z identyfikatorów segmentów. Zapisać w dokumentacji i przetestować na kilku przykładach.
- **Brak poolera i wybór tokenu dla rollout:** klasyfikacja idzie przez głowicę dodawaną przy fine-tuningu (z pamięci, do sprawdzenia w konfiguracji modelu). Dla attention rollout trzeba wybrać, której pozycji (zwykle [CLS]) dotyczy wiersz wynikowej macierzy, i to zapisać.
- **Rollout a destylacja (zastrzeżenie przy cytowaniu):** strata destylacyjna dotyczy wyjść i kierunków stanów ukrytych, a nie macierzy attention, więc nie ma podstaw, by zakładać, że attention studenta ma tę samą strukturę co BERT-base. Wnioski o rollout dla DistilBERT nie przenoszą się automatycznie na BERT-base (plan dopuszcza go jako rozszerzenie). To hipoteza do rozważenia przy interpretacji, nie wynik. Wiąże się z ostrożnością wobec attention jako wyjaśnienia z notatek o Jain i Wallace oraz Bastings i Filippova (tam BiLSTM, tu transformer).
- **Metryki usuwania słów a [MASK]:** model był pretrenowany z MLM i dynamicznym maskowaniem, więc token [MASK] jest mu znany z pretrenowania, ale w naszym fine-tuningu na SST-2 i SNLI już się nie pojawia. Czy zastąpienie znacznikiem maski jest mniej „poza rozkładem" niż usunięcie tokenu, jest otwartym pytaniem i dokładnie tym, co bada pytanie badawcze 1 (zależność wierności od strategii usuwania). Wpisać jako hipotezę do sprawdzenia empirycznie, nie jako założenie.
- **Uzasadnienie wyboru modelu:** mniej parametrów i krótszy czas inferencji przydają się przy wolnych metodach (SHAP, LIME), które wymagają wielu przebiegów. Liczby autorów (CPU, batch 1, STS-B) nie przenoszą się wprost na nasz sprzęt i długości tekstów, więc przyspieszenie zmierzyć sami.
- **Zakres wniosków:** w planie DistilBERT jest jedynym (lub głównym) transformerem, więc w dyskusji pisać „dla destylowanego transformera", a nie „dla transformerów". Jeśli czas pozwoli, para fine-tuningowanych BERT-base i DistilBERT to naturalne porównanie (czy destylacja zmienia zgodność metod). Do rozważenia, nie decyzja.
- **Raportowanie ziaren:** praca podaje medianę z 5 uruchomień dla GLUE, co jest wzorcem dla raportowania zmienności fine-tuningu. Może się przydać przy dodatku „stabilność" z Harmonogramu (czy wyjaśnienia zmieniają się między ziarnami fine-tuningu), jeśli go wybierzemy.
- **Tło do stanu wiedzy:** wystarczy 1-2 zdania w opisie modeli, praca nie dotyczy XAI.

## Cytaty (krótkie, ze stronami)

- "retaining 97% of its language understanding capabilities" (abstrakt, s. 1; numer strony do potwierdzenia z PDF)

## Pytania i wątpliwości

- Jakie wartości mają $T$, wagi składników straty i zakres warstw dla $L_{cos}$? Nie dla naszego projektu kluczowe, ale potrzebne, jeśli opisujemy destylację precyzyjniej. Do sprawdzenia w kodzie i karcie modelu.
- Który punkt kontrolny użyć (wersja z rozróżnianiem wielkości liter czy bez)? Wpływa na tokenizację i mapowanie na słowa dla zgodności z e-SNLI. Pracy to nie rozstrzyga (istnienie obu wersji z mojej wiedzy).
- Czy tokenizer DistilBERT na pewno nie zwraca identyfikatorów segmentów i jak najlepiej oddzielić H od P przy mapowaniu subtokenów na słowa? Do sprawdzenia w Etapie 2 razem z agregacją podsłów do słów.
- Czy wartość „97%" cytować jako stosunek wyników zbiorczych (ok. 96,9% z tabeli), a nie jako jakość na każdym zadaniu? Tak, i dopisać zastrzeżenie o nierównej stracie (RTE -9,4 pkt).
- Czy rozbieżności tekst-tabela (v4) wynikają z różnic między wersjami arXiv (v1-v3)? Jeśli ktoś w zespole będzie cytował liczby z SQuAD i wariantu D, sprawdzić.
- Do przeczytania: Hinton i in. 2015 (destylacja wiedzy, źródło definicji strat), Turc i in. 2019 (inicjalizacja studenta), Michel i in. 2019 (przycinanie głowic attention, powiązane z rolą głowic omawianą w notatce o Bastings i Filippova).
- Zweryfikować: numer strony cytatu.