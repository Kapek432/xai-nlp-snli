# Etap 3 - pilot Gaussa-Legendre’a dla IG BiLSTM

## Wynik i zakres wniosku

Cztery ustalone przypadki PAD/seed 42 spełniły robocze kontrole nowego wariantu Gaussa-Legendre’a. Nie było timeoutów ani błędów wykonania. Najdłuższy SNLI zakończył pełny pomiar z kontrolą Captum w około 79 sekund; wcześniejszy Simpson z limitem 8192 nie ukończył tego przypadku w 180 sekund. To obiecujący kandydat do dalszej walidacji B, nie globalne zatwierdzenie nowego protokołu.

Wynik 4/4 dotyczy NOWEJ definicji kontroli, nie rygorystycznego kryterium estymatora Simpsona 1e-5. Gauss ze stałą liczbą punktów nie zwraca takiego estymatora. Wcześniejszych 339 sukcesów i 201 niepowodzeń nie przepisano. Nie można z tego pilota wnioskować, że Gauss osiągnął taką samą precyzję L1 jak zbieżny Simpson albo że zawsze jest szybszy przy identycznej dokładności.

## Metoda i kryteria ustalone przed pomiarem

Użyto dokładnie tych samych checkpointów, tekstów val, masek, PAD, seed 42 i klas celu co w czterech przypadkach pilota budżetu. Zachowano CPU/float64, środowisko źródłowego eksperymentu i limit 180 sekund na cały proces workera. Nie zmieniano produkcyjnego IG ani wag. Nowa reguła używa własnej implementacji Gaussa-Legendre’a z 256 i 1024 punktami; wagi i węzły przeliczono z [-1,1] na [0,1], bez normalizowania wynikowych atrybucji.

Zachowano progi bezwzględnego błędu zupełności ≤ 0.01 logitu na obu poziomach, maksymalnej różnicy ważności tokenu między poziomami ≤ 0.001, zgodności oryginalnego logitu float32/64 ≤ 1e-4 i wybranych pochodnych z różnicami skończonymi ≤ 0.001 względnie. Nie wymagamy nieistniejącej flagi estymatora Simpsona. Zamiast niej nowy wariant jawnie ocenia dwie ustalone reguły, ich stabilność i dodatkowe kontrole poniżej. Mała różnica dwóch reguł i mały błąd sumy nie są ścisłą gwarancją dokładności każdego tokenu.

Każdy pomiar zawiera niezależne wywołanie Captum z 256 punktami, method=gausslegendre, internal_batch_size=1 i return_convergence_delta=True. Porównano pełne surowe atrybucje embeddingów z atol=1e-5 i rtol=1e-4. Dla 1024 punktów nie uruchamiano oddzielnego Captum; ten poziom sprawdzono zupełnością, stabilnością i dostępnymi odniesieniami Simpsona. Dla dwóch CDSC-E istniejących zbieżnych wyników Simpsona wymagano dodatkowo maksymalnej różnicy tokenu ≤ 0.001. Dla SNLI brak takiego zbieżnego odniesienia zapisano jako nieocenione, a nie jako niezależne potwierdzenie dokładności.

Dokumentację API odczytano przez Context7: [oficjalny przewodnik Captum](https://github.com/meta-pytorch/captum/blob/master/docs/extension/integrated_gradients.md). Zamrożono także wersję Captum w planie. Zwracany przez Captum convergence_delta jest diagnostyką zupełności, nie dowodem ogólnej zbieżności funkcji nieliniowej.

## Cztery przypadki

- `cdsc_e--bilstm--b--fasttext`, 12 tokenów: Gauss 12.29 s; Simpson 8192: 27.88 s. Błąd sumy przy 256/1024 punktach: -0.000702831 / -6.64038e-05 logitu. Maksymalna różnica tokenu między regułami: 0.000415292. Wszystkie wymagane kontrole nowego wariantu spełnione.
- `cdsc_e--bilstm--b--fasttext`, 62 tokenów: Gauss 38.46 s; Simpson 8192: 84.66 s. Błąd sumy przy 256/1024 punktach: -0.000122012 / -4.41467e-05 logitu. Maksymalna różnica tokenu między regułami: 0.00028239. Wszystkie wymagane kontrole nowego wariantu spełnione.
- `snli--bilstm--b--glove`, 7 tokenów: Gauss 10.31 s; Simpson 8192: 30.26 s. Błąd sumy przy 256/1024 punktach: -0.000561575 / 0.000626283 logitu. Maksymalna różnica tokenu między regułami: 0.000869183. Wszystkie wymagane kontrole nowego wariantu spełnione.
- `snli--bilstm--b--glove`, 111 tokenów: Gauss 79.37 s; Simpson 8192: timeout 180 s. Błąd sumy przy 256/1024 punktach: -0.00275774 / 0.000327297 logitu. Maksymalna różnica tokenu między regułami: 0.000908014. Wszystkie wymagane kontrole nowego wariantu spełnione.

Maksymalna różnica surowej atrybucji własnej implementacji i Captum przy 256 punktach wyniosła 4.7111e-10. Maksymalna różnica atrybucji tokenu między poziomami w pilocie to 0.000908014 przy progu 0.001; przypadki SNLI znajdują się stosunkowo blisko tego progu.

Dla dwóch CDSC-E różnica tokenu Gauss 1024 względem zbieżnego Simpsona wyniosła około 9.06e-5 i 7.44e-5, poniżej roboczego progu 0.001. To odniesienie dotyczy wyłącznie tych dwóch przypadków. Dla krótkiego SNLI bezwzględny błąd sumy przy 1024 punktach był nieco większy niż przy 256, choć oba zmieściły się w progu. Nie zakładamy monotonicznego spadku błędu ani nie ogłaszamy matematycznej zbieżności na podstawie dwóch poziomów.

## Koszt i ograniczenia

Pomiar obejmuje 1280 kroków własnej reguły, 256 kroków referencji Captum, skan ścieżki w 257 punktach oraz kontrole pochodnych. Czasy zawierają generowanie reguł, importy i ładowanie modelu. Pomiary Simpsona mają inny mechanizm zatrzymania i dodatkowe wymaganie estymatora błędu; koszty porównujemy jako obserwowane koszty dwóch protokołów, nie jako równoważny benchmark tej samej dokładności. Wyniku nie ekstrapolujemy na GPU, inne seedy lub wszystkie teksty.

Wybór czterech przypadków był eksploracyjny po poprzedniej walidacji, ale został zamrożony przed tym pomiarem. Są to dwa modele i tylko seed 42 oraz skrajne długości. Inne długości mogą być trudniejsze; w poprzednim pilocie krótszy CDSC-E wymagał więcej punktów niż dłuższy. Nie wykonujemy testów istotności ani populacyjnych przedziałów ufności. Zgodność numeryczna nie jest jeszcze oceną wierności lub użyteczności wyjaśnień.

## Dalszy krok

Kandydat wymaga kontroli na pełnej istniejącej kohorcie B: 5 wariantów × 3 seedy × 6 wejść val = 90 przypadków PAD, z tymi samymi nowymi kryteriami, Captum i limitem czasu. Nie trzeba ponownie trenować modeli ani powtarzać pierwotnych 540 prób PAD/UNK. Na etapie pilota tych 90 przypadków jeszcze nie uruchomiono; późniejsze uruchomienie opisano poniżej. Dopiero taka kontrola pokaże pokrycie na wszystkich wariantach B; nie wybieramy po wyniku dodatkowych łatwiejszych tekstów i nie ukrywamy niepowodzeń.

## Artefakty i odtworzenie

- [Zamrożony plan nowego wariantu](../results/bilstm_ig_gauss_pilot_plan.json).
- [Porównanie wyników i kosztów](../results/bilstm_ig_gauss_pilot_analysis.json).
- [Dowód integralności i wznowienia](../results/bilstm_ig_gauss_pilot_verification.json).
- [Własna reguła Gaussa](../explain/gauss_diagnostic.py).
- [Kontroler pomiaru](../scripts/pilot_bilstm_ig_gauss.py).
- [Skrypt analizy](../scripts/analyze_bilstm_ig_gauss_pilot.py).

```bash
uv run --no-sync python scripts/pilot_bilstm_ig_gauss.py --prepare --run
uv run --no-sync python scripts/analyze_bilstm_ig_gauss_pilot.py
```

Surowe przypadki i indeks znajdują się w `results/large/bilstm_ig_gauss_pilot/<pilot_id>/`. Sprawdzono ponowne uruchomienie po zakończeniu: nie uruchomiło żadnego workera i zachowało identyczne bajty czterech wyników. Ponownie zweryfikowano wszystkie 540 historycznych przypadków i ich oryginalne werdykty. Nowy wariant jest oddzielną przestrzenią wyników.

Kontrole: 54 passed, Ruff i git diff --check. Testy sprawdzają momenty reguł 256/1024 do stopnia 6, dodatniość wag i ich sumę, dokładną atrybucję wielomianu oraz zgodność z Captum, a także rzeczywisty timeout procesu, brak powtórzeń po wznowieniu, zmienione bajty i blokadę drugiego kontrolera. Momentowe testy reguły i przykład wielomianowy nie gwarantują dokładności dla dowolnego LSTM.

Przygotowano i uruchomiono [walidację Gaussa na 90 przypadkach B](Etap3%20-%20walidacja%20Gaussa%20B%20BiLSTM.md): cztery wyniki przejęto z pilota bez ponownych obliczeń, a 86 nowych pomiarów realizuje kolejka z checkpointami i odczytem statusu w trakcie pracy. Wyniki końcowe pozostają do zebrania i analizy; protokół nie jest automatycznie zatwierdzany.
