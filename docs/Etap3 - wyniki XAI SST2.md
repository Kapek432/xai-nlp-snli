# Etap 3 - odebrane wyniki XAI SST-2

Źródło: `/Users/klipiec/Desktop/xai-evaluation/sst2_xai_outputs.zip`. Paczka została zweryfikowana i zaimportowana do lokalnych `results/experiments/` oraz `results/xai_colab/sst2/`. Oryginał pozostaje zachowany. Duże wyniki, źródłowe snapshoty i logi są lokalne oraz ignorowane przez Git; raport integralności i podsumowanie analizy są wersjonowane.

## Kompletność i pochodzenie

Kontrola objęła wszystkie 25 715 plików manifestu wyjściowego, SHA-256 archiwum i jego zgodność z zamrożoną paczką wejściową o ID `352311f7470229a49516e4fe05dfa19d8179456d0674c0ded99786e104b38efc`. Dane i trzy lokalne checkpointy porównano z hashami wejścia. Sprawdzono definicje, rzeczywiste ID/treści/etykiety prób, checksumy przykładów, siatkę i algebrę comp/suff, kompletność publikacji oraz historie i kopie kodu z wejścia. Kod z odebranego archiwum nie był wykonywany.

Wyniki pochodzą z Tesli T4: Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0 i Transformers 5.20.2. Dowód CUDA zawiera siedem przechodzących testów bez skipów i kontrolę własnego checkpointu. Import nie oznacza lokalnego wykonania CUDA.

- Szybka faza: 18 ukończonych jobów po 872 przykłady, razem 15 696 wyjaśnień i 156 960 rekordów comp/suff.
- Wolna faza: 21 ukończonych jobów po 250 przykładów, razem 5250 wyjaśnień i 52 500 rekordów comp/suff.
- Osobny pilot walidacyjny: siedem jobów po dziesięć przykładów, 70 wyjaśnień i 700 rekordów comp/suff.

Łącznie badawcza macierz SST-2 ma 39 jobów i 20 946 wyjaśnień. To powtarzane oceny metod/modeli na 872 unikalnych wejściach testowych, z zagnieżdżoną próbą 250; nie 20 946 niezależnych tekstów. Seedy modeli to 42/43/44, a random/LIME/SHAP mają osobne seedy 101/102/103. Pilot pozostaje poza wynikami badawczymi. Zachowano jedną wcześniejszą nieudaną próbę IG i późniejszą ukończoną publikację, bez dublowania wyników.

Dowód: `results/sst2_xai_import_verification.json`. Obejmuje osobne joby, manifesty, checkpointy, środowisko, liczebności i czasy zapisanych wywołań. Manifesty wejścia/wyjścia i kod wykonanej kontroli importu są zachowane w katalogu provenance wskazanym przez raport.

## Rzeczywisty czas SST-2

Suma czasów ściennych 39 ukończonych wywołań wynosi około 2 h 53 min. Z tego SHAP zajmuje około 96 min, LIME 30 min i IG 29 min. Są to czasy zapisanych ukończonych wywołań, obejmujące ładowanie, weryfikację i publikację; nie są pomiarem rozliczonych jednostek GPU ani całego czasu sesji. Wznowione wywołanie może korzystać z cache, a wcześniejsza przerwana próba jest zapisana oddzielnie. Nie przeliczamy tych wartości bezpośrednio na PolEmo lub NLI o innych długościach wejść.

## Pierwsza analiza warunkowa

Analiza obejmuje wszystkie 39 jobów badawczych i 30 sparowanych kontrastów metoda minus random. Porównania zachowują ten sam seed treningu i checkpoint. Metody losowe są zestawione z randomem o tym samym seedzie metody, a deterministyczne z random101. Użyto istniejącego zweryfikowanego modułu bootstrap: 1000 resampli po ID, seed bootstrapu 42, punktowe percentylowe CI 95%. Pilot został wykluczony.

Dla szybkich metod kontrasty wykorzystują wspólne 872 ID. Porównania wolnych metod z pełnym randomem używają jawnego intersection na 250 ID z raportem pominiętych przykładów. Seedy nie są poolowane jako niezależne teksty. Przedziały są warunkowe na checkpoint i seed wyjaśnienia; nie estymują zmienności między treningami. Nie stosujemy korekty wielokrotnych porównań, p-value ani automatycznego wyboru zwycięzcy.

Indeks i hash pełnego raportu: `results/sst2_xai_statistics_verification.json`. Na potrzeby bezpośrednich wspólnych figur przygotowano następnie osobną analizę wszystkich metod na tych samych 250 ID: [wykresy i wnioski](Etap3%20-%20wykresy%20i%20wnioski%20SST2.md). Oryginalne statystyki 872/250 pozostają zachowane. Duży raport pozostaje w wersjonowanej historii `results/statistics/<analysis_id>/`; jego rekordy są podstawą dalszych figur i interpretacji. Wyższe comp i niższe suff oznaczają korzystniejszy wynik w ramach konkretnego protokołu perturbacji, a nie dowód poprawności wyjaśnienia lub ogólnej przewagi języka/metody.

## Dalszy zakres

SST-2 ma pierwszą kompletną konfigurację ewaluacji transformerów. Pozostałe trzy zbiory, ablacje, embeddingi pretrained, wariant B oraz integracja aplikacji nadal pozostają w zaakceptowanym planie. Dla dalszych długich przebiegów wdrożono [automatyczny trwały zapis i wznowienie przez CLI](Etap3%20-%20trwaly%20postep%20Colab%20CLI.md); same pliki na dysku Colaba nie zabezpieczają przed zakończeniem sesji ani wyczerpaniem przydziału GPU.
