# [Hooker i in., 2019] A Benchmark for Interpretability Methods in Deep Neural Networks

**Link:** https://arxiv.org/abs/1806.10758 (PDF: https://arxiv.org/pdf/1806.10758v3), NeurIPS 2019 (wg stopki w pobranym PDF), kod autorów: https://bit.ly/2ttLLZB  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (tekst główny, bibliografia i dodatek z Tabelą 2). Rysunków (Fig. 1-8) nie widziałem, więc wnioski o nich opieram na podpisach i tekście, a liczby biorę z Tabeli 2.  
**Grupa tematyczna:** ocena wyjaśnień (metryka wierności, ROAR)

---

## Problem i teza

Nie ma „prawdy" o tym, które cechy są ważne dla modelu, więc trudno ocenić, czy estymator ważności cech jest dokładny. Popularna ocena przez usuwanie „ważnych" cech i pomiar spadku jakości (za Samek i in. 2017) miesza dwa efekty: utratę informacji i przesunięcie rozkładu (zmodyfikowane wejścia nie pochodzą z rozkładu treningowego). Autorzy proponują **ROAR** (_RemOve And Retrain_): usuwamy cechy uznane za ważne **w zbiorze treningowym i testowym**, trenujemy model od nowa i patrzymy na jego dokładność. Teza: bez retreningu nie da się rozdzielić jakości rankingu od artefaktu modyfikacji, a po retreningu popularne estymatory bazowe wypadają **nie lepiej niż losowy ranking**.

## Metoda

- **ROAR (sekcja 3):** estymator daje ważność każdej cechy wejścia, sortujemy, top t% cech zastępujemy ustaloną „nieinformatywną" wartością (tu średnia kanału), robimy to dla całego train i test, **trenujemy nowy model od losowej inicjalizacji** i mierzymy dokładność na zmodyfikowanym teście. Im bardziej spada, tym trafniejszy estymator. Powtórzenia: 5 treningów na każdy estymator i poziom t.
- **KAR (_Keep And Retrain_, dodatek):** odwrotność, zostawiamy top t% cech, resztę zastępujemy stałą.
- **Punkty odniesienia niezależne od modelu:** ranking losowy i filtr Sobela (krawędzie). Mają być dolną granicą, którą każda metoda zależna od modelu powinna przebić.
- **Walidacja na danych syntetycznych:** 16 wymiarów, 4 informatywne, model liniowy (najmniejsze kwadraty). Bez retreningu najgorszy możliwy ranking (odwrócona prawda) wygląda na „działający", bo sam fakt zastąpienia cech psuje model. ROAR pokazuje brak spadku, dopóki nie zaczną znikać cechy informatywne (ok. 75% usuniętych).
- **Estymatory:** bazowe: gradient (GRAD), Guided Backprop (GB), Integrated Gradients (IG; baseline czarny obraz, k = 25). Zespołowe (15 próbek): SmoothGrad (SG, średnia), SmoothGrad-Squared (SG-SQ, średnia kwadratów) i VarGrad (VAR, wariancja). Autorzy podkreślają, że wyniki bazowych nie powinny być uogólniane na inne metody.

## Dane i konfiguracja eksperymentów

- **Obrazy:** ImageNet, Food 101, Birdsnap. Model: ResNet-50 (i do wyjaśnień, i do ponownego treningu).
- Poziomy t = 10, 30, 50, 70, 90%. 18 estymatorów (bazowe, zespołowe, kwadraty), łącznie 540 zmodyfikowanych zbiorów. Dokładność bez modyfikacji (średnia): ImageNet 76,68%, Food 101 84,54%, Birdsnap 66,65%.
- Metryka: dokładność top-1 na zmodyfikowanym teście, średnia z 5 treningów.

## Wyniki i wnioski

- **Usuwanie informacji jest trudne:** po losowym zastąpieniu 90% pikseli ImageNet model po retreningu ma nadal 63,53% (vs 76,68%). Bez retreningu ta sama modyfikacja daje 0,5%. Autorzy wnioskują, że w obrazach jest duża redundancja, a spadki bez retreningu to głównie przesunięcie rozkładu.
- **Estymatory bazowe (GRAD, IG, GB) nie biją losowości** na żadnym zbiorze i progu, a różnice między nimi są małe (np. Birdsnap, t = 90%: rozstrzał best-worst ok. 4,2 pkt). Przykład z Tabeli 2 (ImageNet, ROAR, t = 90%): losowy 63,53, GRAD 66,75, IG 68,20, GB 70,38 (wyższa dokładność = gorszy estymator). Wypadają też na poziomie Sobela lub gorzej. Bez retreningu te same estymatory „wyglądają na działające" (Fig. 3).
- **SmoothGrad klasyczny** nie przebija losowości, a dla GRAD i IG bywa gorszy niż pojedynczy estymat, mimo większego kosztu.
- **SmoothGrad-Squared i VarGrad** wyraźnie poprawiają wszystkie estymatory bazowe i znacznie biją losowy ranking (ImageNet, t = 90%: SG-SQ-GRAD 11,09, VAR-GRAD 10,41, a losowy 63,53). Który estymator bazowy jest najlepszy, zależy od zbioru (ImageNet i Food 101: owijanie GRAD, Birdsnap: GB). Autorzy nie wyjaśniają w pełni, dlaczego to działa, nazywają to „emergent behavior" i zostawiają jako przyszłą pracę.
- **Samo podniesienie do kwadratu** (czyli ranking wg wartości bezwzględnej) lekko poprawia wszystkie estymatory (ponad losowość), ale nie tłumaczy dużych zysków SG-SQ i VAR.
- **KAR słabo rozróżnia estymatory** (wszystkie w wąskim przedziale), ROAR jest bardziej dyskryminujący.

## Ograniczenia

- **Tylko obrazy i tylko ResNet-50.** Brak tekstu, brak transformerów. Wniosków o IG nie wolno przenosić na DistilBERT i NLP bez sprawdzenia. W obrazach piksele są silnie redundantne, w tekście nie wiem, czy tak jest (to hipoteza, nie wynik).
- **Oceniany jest nowy model, nie ten wyjaśniany.** Architektura ta sama, wagi inne. Autorzy argumentują, że ROAR i tak jest sensowny (spadek przy usuwaniu ważnych cech = wskaźnik jakości), ale to ocena informatywności cech dla klasy modeli, nie wierność względem jednego konkretnego modelu.
- **Redundancja cech:** dokładność może nie spaść, dopóki nie zniknie cały zestaw redundantnych cech (stąd pomiar na wielu poziomach t, szukanie punktu przegięcia).
- **ROAR nie działa wprost dla modeli, które same wybierają cechy** (np. L1, pień decyzyjny): trzeba zamaskować cechy ignorowane przez model albo przeliczać ważność po każdym treningu. Autorzy uznają ROAR za poprawny dla modeli liniowych, MLP i sieci głębokich.
- **Koszt:** 540 zbiorów × 5 treningów. Dla nas nierealne w pełnej skali.
- **Ograniczony zestaw estymatorów** (brak LIME, SHAP, metod dla transformerów), dobrany wg dostępności kodu. Autorzy zaznaczają, że wyniki bazowych nie są reprezentatywne dla innych metod.
- Drobne niespójności: w tekście głównym t = 0-100%, w eksperymentach 10-90%. W Tabeli 2 etykieta „GP" prawdopodobnie oznacza GB.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Uzasadnienie ograniczeń ERASER (główne zastosowanie):** comprehensiveness i sufficiency z naszego planu to wariant „usuń i oceń bez retreningu", dokładnie ta klasa metod, którą ta praca krytykuje. To potwierdza trzeci raz (po Samek i in., Ribeiro i in., Bastings i Filippova) zastrzeżenie o OOD, a Bastings i Filippova odsyłali właśnie tu. W sekcji ograniczeń metryk trzeba opisać: spadek pewności po usunięciu słów może wynikać z nienaturalnego wejścia, a nie z ważności słów.
- **Uwaga do punktu odniesienia „losowe ważności":** według autorów bez retreningu estymatory wyglądają na działające, a po ROAR nie biją losowości. Dla nas wynika z tego ryzyko (hipoteza, nie wynik dla tekstu): przebicie losowego rankingu w ERASER bez retreningu może być warunkiem koniecznym, ale niewystarczającym dowodem trafności. W dyskusji nie pisać „metoda X jest wierna", tylko „metoda X wypada lepiej niż losowa wg ERASER".
- **Opcjonalny test ROAR na małej skali (do rozważenia, nie decyzja):** retrening kosztuje, więc nie dla DistilBERT w pełnej macierzy. Można rozważyć wariant na LSTM/CNN lub baseline'ie TF-IDF + regresja logistyczna, na jednym zadaniu, kilku k i kilku ziarnach, tylko jeśli będzie zapas czasu. Do ustalenia: czym zastępować usunięte słowa (np. [UNK]/[PAD], model musi nauczyć się je ignorować) i jak obsłużyć modele z doborem cech (zob. ograniczenie wyżej). Można to opisać też tylko jako ograniczenie bez eksperymentu.
- **Znak ważności (IG, SHAP):** w obrazach samo podniesienie do kwadratu (czyli wartość bezwzględna) poprawiło wszystkie estymatory. U nas ważności IG i SHAP mają znak, a ERASER usuwa top-k%, więc trzeba zdecydować i zapisać, czy ranking idzie po wartości ze znakiem, czy po module. To decyzja metodologiczna, a wynik z obrazów nie przenosi się automatycznie na tekst.
- **SmoothGrad / VarGrad:** nie ma ich w planie. Wynik, że IG samo jest słabe, a wariancja gradientu po szumie świetna, to ciekawostka do stanu wiedzy, ale to wyniki dla obrazów. Nie zakładamy, że IG na embeddingach DistilBERT zachowa się tak samo, i to jest właśnie do sprawdzenia na naszych krzywych (łatwo pokazać, że uzyskujemy odmienny lub zgodny wynik).
- **Model-niezależne punkty odniesienia:** idea, że oprócz losowego rankingu warto mieć drugi, niezależny od modelu (tu Sobel), jest uzasadnieniem dla naszego baseline'u losowego. Odpowiednik dla tekstu (np. ranking po częstości lub pozycji słowa) to mój pomysł, nie z pracy.
- **Powiązanie z wcześniejszymi notatkami:**
    - Samek i in. (pixel flipping, w tej pracy ref. [30]): to jest bezpośredni przedmiot krytyki,
    - Bastings i Filippova: ta praca jest źródłem ich zastrzeżenia o OOD (Hooker i in. 2019), więc można je cytować razem,
    - Jain i Wallace: oni też oceniają wyjaśnienia przez usuwanie (LOO), więc ten sam zarzut dotyczy ich metryki odniesienia.

## Cytaty (krótkie, ze stronami)

- "removing information is quite hard" (s. 1, sekcja 1)

## Pytania i wątpliwości

- Czy wynik „IG nie bije losowości po retreningu" przenosi się na tekst i transformery? W pracy tego nie ma. Czy redundancja słów w tekście jest podobna do redundancji pikseli?
- Czy na naszej małej skali (np. baseline TF-IDF + LR, SST-2) ROAR da się wykonać tanio i czy jego wynik zgodzi się z ERASER? Do oceny kosztów w Etapie 3.
- Czym zastępować słowa i jak ustalić wartość „nieinformatywną", żeby retrenowany model mógł nauczyć się ją ignorować?
- Jak rozstrzygnąć znak vs moduł w rankingu top-k% dla IG i SHAP? Do zapisania w sekcji metodologii.
- Do przeczytania: Adebayo i in. (sanity checks, ref. [3] w tej pracy), Kindermans i in. 2017 (niewiarygodność saliency, ref. [19]), Jacovi i Goldberg 2020 (definicja wierności), oryginalny ERASER (DeYoung i in.) pod kątem tego, jak sami adresują problem OOD.
- Zweryfikować w PDF: numer strony cytatu, oznaczenie „GP" vs „GB" w Tabeli 2, sprawdzić Fig. 3-4 (nie widziałem rysunków).