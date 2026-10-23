# [Samek i in., 2021] Explaining Deep Neural Networks and Beyond: A Review of Methods and Applications

**Link:** https://arxiv.org/abs/2003.07631 (PDF: https://arxiv.org/pdf/2003.07631), Proceedings of the IEEE 2021, DOI 10.1109/JPROC.2021.3060483 **Data czytania:** 2026-10-09 **Status:** przeczytany dokładnie (sekcje I-VIII w całości, sekcja IX w większości); pobrany tekst urywa się w środku sekcji IX, więc nieprzeczytane: końcówka sekcji IX (kierunki rozwoju), zakończenie oraz dodatki A-C (szczegóły wygładzonego IG, implementacja LRP, lista oprogramowania i glosariusz metod) **Grupa tematyczna:** przegląd (z mocnym wątkiem: ocena wyjaśnień)

---

## Problem i teza

Autorzy (Fraunhofer HHI, TU Berlin) przedstawiają przegląd metod wyjaśniania głębokich sieci neuronowych, ze szczególnym naciskiem na wyjaśnienia **post-hoc**, wyjaśniają ich podstawy teoretyczne, **porównują metody eksperymentalnie** (pod kątem wierności, interpretowalności dla człowieka i czasu działania), formułują dobre praktyki stosowania i pokazują zastosowania. Zastrzegają, że nie jest to przegląd encyklopedyczny, tylko „nieco stronniczy punkt widzenia" oparty w dużej mierze na własnych pracach (stąd silny nacisk na LRP).

## Metoda

- **Wyjaśnienie lokalne (sekcja II):** model f: R^d -> R przybliżony lokalnie liniowo wokół punktu odniesienia (_root point_): R_i = [∇f(x̃)]_i · (x_i − x̃_i). Trudności dla głębokich sieci: wielkoskalowa i rozproszona natura reprezentacji, **„shattered gradient"** (gradient przypomina szum, liczba nieciągłości rośnie wykładniczo z głębokością) oraz szukanie punktu odniesienia, który nie jest przykładem adwersarialnym.
- **Cztery rodziny metod (sekcja III):**
    - _Interpretable Local Surrogates_ (LIME, LORE, Anchors): lokalny model liniowy dopasowany na rozkładzie wokół x, wkłady R_i = v_i x_i,
    - _Occlusion Analysis_: R_i = f(x) − f(x ⊙ (1 − m_i)). Wartości Shapleya i Kernel SHAP są ujęte jako rozszerzenie occlusion (wiele wzorców okluzji, nie jedna cecha naraz),
    - _Gradient-based_: **Integrated Gradients** (całka gradientu od punktu odniesienia do x, własność kompletności, dyskretyzacja w N krokach) i **SmoothGrad** (uśrednianie gradientu po szumie). W eksperymentach autorzy używają wariantu IG z wygładzaniem (Expected Gradients-podobny: uśrednienie po kilku ścieżkach z losowych punktów blisko zera),
    - _LRP_: redystrybucja wyniku wstecz przez warstwy z zasadą zachowania relevance (m.in. reguła LRP-γ), traktowana jako wygładzony gradient.
- **Inne podejścia (III-E):** modele samowyjaśniające (m.in. z mechanizmem attention, którego inspekcja „może dostarczyć użytecznych wniosków"), metody dla konkretnych architektur (m.in. rozszerzenia LRP dla LSTM i attention w tłumaczeniu maszynowym), wyjaśnienia na poziomie konceptów (TCAV).
- **Kryteria oceny (sekcja IV):** (1) wierność / „faithfulness/sufficiency", (2) interpretowalność dla człowieka, (3) zastosowalność i czas działania. Autorzy wprost przyznają, że ocena jest utrudniona brakiem „złotych" wyjaśnień.
- **Teoria (sekcja V):** wartości Shapleya (z funkcją wypłaty jako warunkowa wartość oczekiwana lub v(S) = f(x_S), czyli cechy poza S ustawione na zero), rozwinięcie Taylora i Deep Taylor Decomposition. Twierdzenia: dla modeli liniowych occlusion (rozmiar 1, wartość zastępcza 0), rozwinięcie Taylora i wartości Shapleya dają ten sam wynik. Dla sieci z ReLU bez biasów IG na ścieżce {tx} jest równoważne rozwinięciu Taylora (a LRP-0 również), co autorzy uznają za argument przeciw całkowaniu po odcinku od zera i uzasadnienie wygładzonego IG.
- **Rozszerzenia (sekcja VI):** wyjaśnienia drugiego rzędu (BiLRP, wskaźnik interakcji Shapleya; dla głębokich sieci w praktyce zwykle niewykonalne), „neuralizacja" modeli nieneuronowych, selektywność klasowa, **relevance pooling** (sumowanie relevance po grupach cech i przykładów z zachowaniem własności konserwacji) oraz SpRAy (klasteryzacja wyjaśnień w celu wykrywania strategii decyzyjnych, np. artefaktów).

## Dane i konfiguracja eksperymentów

Eksperymenty dotyczą głównie obrazów, nie tekstu:

- **Porównanie metod (sekcja IV):** VGG-16 i ResNet-50 na ImageNet, trzy metody (occlusion z oknem 32×32 i krokiem 16, IG z wygładzaniem: 5 punktów startowych × 5 kroków = 25 ewaluacji, LRP z regułami z [126]).
- **Wierność – pixel-flipping:** usuwanie pikseli od najbardziej do najmniej ważnych (z uzupełnianiem inpaintingiem, żeby uniknąć artefaktów) i obserwacja spadku wyniku sieci, z losowym wyjaśnieniem jako punktem odniesienia.
- **Interpretowalność:** rozmiar pliku JPEG heatmapy jako przybliżenie ilości informacji (mniejszy = bardziej interpretowalny).
- **Czas:** liczba wyjaśnień na sekundę (partie po 16, GPU, PyTorch, średnia z 10 powtórzeń).
- **Przykłady „worked-through":** wiek z twarzy (Adience, VGG-16), płeć z mowy (AudioMNIST), czynniki ryzyka śmiertelności (NHANES I, SHAP z interakcjami).

## Wyniki i wnioski

- **Wierność:** wszystkie trzy metody wypadają znacznie lepiej niż losowe wyjaśnienie. Różnice: LRP lepiej na VGG-16 niż ResNet-50 (struktura sieci wspiera propagację), a **IG ma na początku najszybszy spadek, ale później stagnuje**: koncentruje się na pikselach, na które sieć jest najbardziej czuła, bez pełnego znalezienia istotnego wzorca. Po usunięciu 10% pikseli wynik klasy jest niski, a obraz wygląda niemal nienaruszony, czyli IG zbudował przykład adwersarialny. Occlusion i LRP usuwają dowody klasy stopniowo i kompletnie.
- **Interpretowalność (rozmiar pliku, B):** occlusion ok. 700 (najbardziej „interpretowalne"), LRP 1800-2900, IG 5800-6000 (przytłaczające dla człowieka).
- **Czas (wyjaśnienia/s, VGG-16 / ResNet-50):** occlusion 2,4 / 4,0, IG 5,8 / 8,7, LRP 204,1 / 188,7. Occlusion zależy od liczby ponownych wywołań modelu, IG od liczby kroków. Occlusion działa dla dowolnego modelu, IG wymaga gradientu, LRP wymaga struktury warstwowej.
- **Dobre praktyki:** próbować różnych parametrów metod (np. inny preset LRP znacznie poprawił czytelność), demaskować efekty „Clever Hans" (przykłady: znak praw autorskich w klasie „horse", śnieg dla „wolf" w pracy Ribeiro i in.), iteracyjnie walidować i poprawiać model, dbać o interpretowalne cechy wejściowe, patrzeć na interakcje (pierwszego rzędu można przeoczyć ważne efekty).
- **Zastosowania (sekcja VIII):** wykrywanie artefaktów danych (SpRAy), analiza uczenia (Atari Breakout), nauka (medycyna, geofizyka, neuronauki, chemia, fizyka). Dla tekstu wymieniono jedynie prace cząstkowe (np. LRP dla LSTM, attention w tłumaczeniu).
- **Wyzwania (sekcja IX):** brak uzgodnionej definicji optymalnego wyjaśnienia i brak złotych wyjaśnień, a ocena pośrednia (pixel-flipping) i aksjomatyczna mają swoje ograniczenia (aksjomaty „zbyt ogólne"). Dane syntetyczne ze znanymi wyjaśnieniami dają ocenę bezpośrednią, ale trzeba wykazać ich reprezentatywność. Wyjaśnienia można **manipulować** (zmiana modelu bez zmiany predykcji lub niewielkie perturbacje wejścia). Wyjaśnienie nie zastępuje certyfikacji modelu, a różne strategie decyzyjne mogą dawać to samo wyjaśnienie.

## Ograniczenia

- **Obrazy, nie tekst.** Wszystkie eksperymenty porównawcze, liczby czasu i rozmiaru heatmap dotyczą ImageNet. Nie wolno ich przenosić na NLP bez sprawdzenia (np. efekt stagnacji IG w pixel-flipping jest wynikiem na obrazach).
- **Stronniczość i zakres:** przegląd skupiony na własnych metodach (LRP), z ograniczonym omówieniem SHAP/LIME w NLP i brakiem omówienia attention rollout.
- **Wariant IG w eksperymentach jest wygładzony i wielościeżkowy** (nie standardowy IG), więc wyniki nie opisują czystego IG.
- **Wierność ocenia się pośrednio** (usuwanie cech), a autorzy sami zwracają uwagę, że metoda się nie sprawdza, gdy usuwanie tworzy artefakty. W ich eksperymencie zapobiega temu inpainting, którego dla tekstu nie ma odpowiednika.
- **Terminologia:** autorzy nazywają kryterium „faithfulness/sufficiency", a opisana procedura (usuwanie najważniejszych cech i spadek wyniku) odpowiada raczej **comprehensiveness** z ERASER. Nie mylić z _sufficiency_ z ERASER (pozostawienie tylko ważnych cech).
- **Interakcje cech** nie są badane w eksperymentach, a wyjaśnienia drugiego rzędu opisano jako trudne obliczeniowo.
- Nie widziałem końcówki tekstu (reszta sekcji IX, zakończenie, dodatki A-C).

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Tło:** spójny opis czterech rodzin (surogaty, occlusion/Shapley, gradienty, LRP), z ujęciem Kernel SHAP jako rozszerzenia occlusion i relacji do IG. Dobre źródło dla akapitu o tym, że różne metody są sobie bliskie teoretycznie (Table I, Propozycja 1: dla modeli liniowych occlusion = Taylor = Shapley). To przydaje się do interpretacji wyników na naszym baseline'ie liniowym (TF-IDF + regresja logistyczna), gdzie metody powinny się zgadzać.
- **Pochodzenie metryk wierności:** pixel-flipping (Algorytm 3) to koncepcyjny przodek comprehensiveness (usuwanie od najważniejszych cech, krzywa spadku, losowy baseline). Uzasadnia nasz plan krzywych w funkcji k oraz losowych ważności jako punktu odniesienia. Samej metryki stąd nie bierzemy, bo formalnie używamy ERASER.
- **Argument do dyskusji o ocenie wierności:**
    - autorzy raportują cały przebieg usuwania (do całkowitego zaniku dowodów), a nie tylko pierwsze procenty. Plan przewiduje k od 1% do 50%, więc warto rozważyć też dłuższe krzywe lub pole pod krzywą i nie opierać wniosków na samym małym k,
    - zjawisko IG (szybki początkowy spadek, potem stagnacja, bo wskazuje cechy, na które model jest najwrażliwszy, a nie pełny wzorzec) to **hipoteza do sprawdzenia na tekście**, nie wynik, który można założyć. W dokumentacji można ją sformułować jako pytanie badawcze,
    - ocena pośrednia ma wspólne zastrzeżenie z notatkami o Ras i in. i Sundararajanie i in.: usunięte wejścia mogą być nienaturalne, a dla tekstu nie ma prostego odpowiednika inpaintingu.
- **Agregacja do poziomu słowa:** sekcja VI-D1 (relevance pooling) wprost mówi, że wyjaśnienia spełniające konserwację (IG, LRP) można sumować po grupach cech i zachowują tę własność. To źródło dla naszej decyzji o sumowaniu atrybucji po wymiarach embeddingu i podsłowach, uzupełniające uwagi z notatki o Sundararajanie i Lundbergu.
- **Czas działania:** praca traktuje czas jako osobne kryterium (tabela wyjaśnień na sekundę). Uzasadnia nasz pomiar czasu metod. Konkretne liczby są dla obrazów, więc nie nadają się jako oczekiwania dla NLP.
- **NLI i interakcje:** sekcja o wyjaśnieniach drugiego rzędu (BiLRP, wskaźnik interakcji Shapleya) i rekomendacja „patrzeć na interakcje" pokazują, że atrybucje pierwszego rzędu mogą pomijać zależności między cechami. Dla NLI (słowa przesłanki i hipotezy) to argument do sekcji o ograniczeniach i do decyzji metodologicznej, jak perturbować parę zdań.
- **Ryzyka interpretacyjne do sekcji ograniczeń:** manipulowalność wyjaśnień, brak złotych wyjaśnień, wyjaśnienie ≠ certyfikacja, efekt „Clever Hans".

## Cytaty (krótkie, ze stron)

- "The faster the curve decreases, the more faithful the explanation method is" (sekcja IV-A; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Czy zjawisko stagnacji IG w pixel-flipping pojawia się też dla tekstu i modeli NLP? Do sprawdzenia empirycznie na naszych krzywych, a w literaturze po obecnych źródłach (np. w ERASER i pracach po nim).
- Jak uwzględnić w tekście odpowiednik inpaintingu (żeby usuwanie słów nie tworzyło artefaktów)? Praca nie omawia tekstu, więc to otwarta decyzja metodologiczna.
- Czy przedstawiona zgodność metod dla modeli liniowych (Propozycja 1) pozwoli nam wykorzystać baseline TF-IDF jako test poprawności implementacji IG, LIME i SHAP? Sensowne do sprawdzenia w Etapie 2.
- Do przeczytania w pełnej wersji (jeśli będzie potrzeba): dodatki A-C (szczegóły wygładzonego IG i lista oprogramowania).
- Literatura wspomniana tylko hasłowo: prace o manipulowaniu wyjaśnieniami (zob. sekcja IX), SpRAy i artefakty zbiorów, wyjaśnienia drugiego rzędu (BiLRP, Integrated Hessians). Artefakty w zbiorach NLI to temat spoza tej pracy, do poszukania osobno.