# Etap 3 - pilot doprecyzowania IG BiLSTM

Pilot zakończył wszystkie pięć zaplanowanych prób: dwie spełniły kryteria, jedna wyczerpała rozdzielczość 4096, a dwie osiągnęły limit 180 sekund. Doprecyzowanie odzyskało jeden wcześniejszy przypadek niezaliczony i zachowało sukces kontroli dodatniej. Nie przyjmujemy tego wariantu jako globalnego protokołu IG dla B; P4 pozostaje otwarty. Wcześniejsza [walidacja stałego Gaussa](Etap3%20-%20analiza%20Gaussa%20B%20BiLSTM.md) nadal ma wynik 48/90.

## Zamrożony zakres i kryteria

Plan `results/bilstm_ig_refinement_pilot_plan.json`, ID `96544dc63d7a701d66b065dc8644ce2e1c6773086c272561b3d9d19fd8e27943`, wiąże pięć jawnie wybranych wejść val, checkpointy, kod i środowisko. Dobór obejmuje kontrolę dodatnią oraz trudne przypadki ujawnione we wcześniejszej walidacji. To eksploracja celowa, bez estymacji odsetka sukcesów w populacji. Nie korzystano z testu ani nie trenowano modeli ponownie.

Każda próba liczy od nowa poziomy Gaussa 256, 512, 1024, 2048 i 4096 na CPU, float64, z PAD i stałym targetem oryginalnej predykcji. Akceptacja jest możliwa najwcześniej przy 1024: dwa ostatnie kolejne poziomy muszą mieć bezwzględny błąd zupełności do 0,01 logitu i maksymalną różnicę atrybucji słownych do 0,001. Pozostają kontrole FP32/FP64, pochodnej przez różnice skończone oraz own/Captum przy 256. Dla kontroli dodatniej dostępna jest także wcześniej zbieżna referencja Simpsona, z progiem różnicy tokenowej 0,001.

To nowy protokół z oknem dwóch ostatnich poziomów. Wcześniejsze nieudane poziomy pozostają w historii, lecz nie blokują późniejszej poprawnej pary. Nie zmieniono progów ani historycznych werdyktów porównania 256/1024. Zgodność dwóch siatek i mały błąd zupełności są diagnostyką, a nie ścisłym oszacowaniem błędu całki. Referencja Captum dotyczy wyłącznie 256; dla pozostałych czterech wejść brak niezależnej zbieżnej referencji Simpsona.

## Pięć wyników

- CDSC-E B/fastText, seed 42, rank 0, 12 tokenów: sukces przy parze 512/1024, różnica 0,0002452, czas 15,21 s. Kontrola dodatnia pozostaje zaliczona; różnica względem referencji Simpsona wynosi 0,00009065.
- CDSC-E B/fastText, seed 42, rank 1, 20 tokenów: sukces przy parze 512/1024, różnica 0,0005773, czas 21,04 s. To jedyny odzyskany wcześniejszy przypadek niezaliczony; nie zmienia jego historycznego werdyktu.
- SNLI B/scratch, seed 43, rank 1, 18 tokenów: brak sukcesu po 4096, czas 75,47 s. Błędy zupełności przy 2048 i 4096 wynoszą odpowiednio +0,0003254 i -0,0012618 logitu, lecz różnica tokenowa 0,00123567 przekracza zamrożone 0,001. Wszystkie trzy kontrole implementacyjne przechodzą.
- SNLI B/scratch, seed 42, rank 5, 111 tokenów: timeout 180,04 s podczas poziomu 2048. Ostatni ukończony poziom to 1024; para 512/1024 nie przechodzi zupełności i stabilności, z różnicą tokenową 0,0234362.
- SNLI B/scratch, seed 44, rank 5, 111 tokenów: timeout 180,04 s podczas poziomu 2048. Ostatni ukończony poziom to 1024; para 512/1024 nie przechodzi zupełności i stabilności, z różnicą tokenową 0,0205675.

Łączny zmierzony czas pięciu procesów, wraz z ładowaniem modeli i kontrolami, wyniósł 471,80 s. Nie jest to pomiar czasu samej kwadratury ani prognoza dla GPU. Nie wystąpiły błędy wykonania; trzy procesy zakończyły obliczenia, dwa zostały przerwane limitem. Dla timeoutów zachowano dzienniki ukończonych poziomów, lecz nie pełne wektory ani końcowy wynik. Czas do ewentualnego sukcesu pozostaje nieznany.

## Odtwarzalność i decyzja

Analizator `scripts/analyze_bilstm_ig_refinement.py` sprawdza hashe i kontekst, ponownie oblicza sumy surowych atrybucji, błędy zupełności, kryteria kolejnych par oraz pierwszy dopuszczalny poziom zatrzymania. Mały raport zawiera także atrybucje trzech zakończonych prób: `results/bilstm_ig_refinement_pilot_analysis.json`. Surowe koperty pięciu prób są w ignorowanym magazynie `results/large/bilstm_ig_refinement_pilot/<pilot_id>/`.

Wznowienie ukończonego pilota zachowało identyczne hashe wszystkich pięciu plików i nie uruchomiło żadnego workera, także dla zapisanych timeoutów. Ponownie sprawdzono hashe wcześniejszych 540 przypadków Simpsona i 90 przypadków stałego Gaussa. Ukierunkowana regresja: 36 testów przechodzi, Ruff i kontrola białych znaków przechodzą. Dowód: `results/bilstm_ig_refinement_pilot_verification.json`.

Wynik uzasadnia zachowanie doprecyzowania jako narzędzia diagnostycznego, ale nie uruchomienie go bezwarunkowo dla całej macierzy. Nie zmieniono ustawień produkcyjnych, wag, zakresu badań ani kryteriów odbioru P4. Przed pełną ewaluacją potrzebna jest osobna decyzja o obsłudze jawnego niepowodzenia numerycznego i budżecie obliczeń; sam wzrost liczby punktów nie rozwiązał trudnych wejść SNLI w tym limicie.
