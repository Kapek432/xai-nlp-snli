# Etap 3 - rzeczywiste porównanie metod w aplikacji

Strona Porównanie metod korzysta z rzeczywistych obliczeń zamiast mocków. Wybierasz dataset EN/PL, dostępny model z własnym seedem, metody oraz tekst lub parę zdań. Domyślnie wybierane są szybsze metody, a LIME i SHAP można dołączyć. Wyświetlone budżety odpowiadają adapterom: IG 50 kroków Captum, LIME 500 perturbacji, SHAP 2049 ocen, seed metod losowych 101. Dostępność zależy od rodziny modelu, checkpointu i flagi danej metody.

## Wspólny model, wejście i klasa

`POST /api/compare` przyjmuje dotychczasowe pola wejściowe, listę `methods` zawierającą 1-8 różnych nazw oraz `include_faithfulness` (domyślnie true). Przed obliczeniami sprawdza flagi funkcji i zgodność metod z rodziną. Jeden wczytany model ustala przewidzianą klasę z oryginalnego wejścia. Ta sama klasa jest następnie jawnie przekazywana każdej metodzie jako target. Blokada modelu obejmuje predykcję, kontrolę pokrycia, wyjaśnienia i metryki. Odpowiedź zawiera oryginalne wejście, predykcję, run_id, target, parametry i pokrycie każdej metody.

Nie stosujemy top-k przed oceną metryk: zachowujemy komplet atrybucji widocznych wystąpień słów w oryginalnej kolejności. Błąd jednej metody ma własny komunikat i nie usuwa pozostałych poprawnych wyników. Błąd comp/suff nie usuwa poprawnie obliczonej heatmapy. Parametry i pochodzenie modelu pozostają jawne, a czas przy metodzie opisuje bieżące interaktywne obliczenie wyjaśnienia, nie koszt pełnego eksperymentu GPU ani powtarzalny benchmark wydajności.

Istniejący `/api/explain` zachowuje publiczne nazwy metod, w tym `linear_weights`, i otrzymuje dodatkowo target, parametry i pokrycie. Pokrycie tokenów neuronowych i pokrycie słów baseline'ów są odrębnymi typami; nie przeliczamy jednego w drugie.

## Heatmapy i comp/suff

Każda metoda pokazuje ten sam oryginalny tekst, a NLI ma odrębne P/H. Zielony/czerwony oznacza znak atrybucji względem przewidzianej klasy; rollout ma niebieską skalę uwagi, a random szarą skalę punktu odniesienia. Natężenie kolorów jest normalizowane osobno. Surowe wielkości ważności różnych metod, zwłaszcza logitów, prawdopodobieństw i uwagi, nie są wspólną skalą. Dla TF-IDF liniowe cechy unigramowe podświetlają tekst, a do 12 najsilniejszych cech, w tym n-gramy, trafia na wykres.

Opcjonalna tabela używa istniejącego `evaluate_faithfulness`: delete, ranking signed, k=1/5/10/20/50, batch 8. Pokazuje każdy punkt i rzeczywistą liczbę wybranych słów, bez uśredniania po k lub po zbiorze. Wartości ujemne są zachowane. Comp to spadek prawdopodobieństwa po usunięciu wybranych słów, suff po pozostawieniu tylko nich; większe comp i mniejsze suff są pożądane. To pomiar jednego przykładu bez CI, nie wynik pełnej ewaluacji jakości. Maskowanie i pełny dashboard krzywych pozostają osobnym zakresem.

`linear_weights` operuje na cechach TF-IDF, a nie wystąpieniach słów, więc nie jest przekazywane do evaluatora słownego. Ma wyjaśnienie i jawny komunikat o niedostępnych comp/suff. Pozostałe metody słowne mogą korzystać z evaluatora również dla baseline'ów. Dla modelu tylko hipoteza interfejs opisuje ignorowaną przesłankę.

Zmiana datasetu lub modelu tworzy nowy kontekst formularza; zmiana tekstu, metod lub wyboru metryk usuwa stary wynik. Odpowiedź musi zgadzać się z dokładnym tekstem, modelem, zestawem metod, run_id oraz targetem. Podczas obliczeń pola robocze są zablokowane i widoczny jest stan oczekiwania. Po obcięciu wejścia tekst poza pełnymi słowami objętymi wyjaśnieniem jest przekreślony, a nie prezentowany jako zerowa ważność. Offsety w P/H i przy znakach Unicode pozostają oryginalnymi pozycjami.

## Weryfikacja

Kontrole HTTP na rzeczywistym małym Transformerze obejmują siedem metod, wspólny run i target, pełne słowa i pięć k, polskie NLI, niepoprawne listy metod, bramki funkcji, częściowy błąd metody, opcjonalne metryki i cechy TF-IDF. Przegląd wskazał ryzyko zmiany publicznej nazwy liniowego wyjaśnienia; test odtworzył regresję, a serializer zachowuje nazwę API. Kontrole frontendowe obejmują wybór metod, identyczność kontekstu, odrzucenie obcego runu/targetu i przekreślanie obciętego tekstu według offsetów Unicode.

Rzeczywiste lokalne API sprawdzono na własnym SST-2 (7 metod, 35 punktów comp/suff), własnym CDSC-E (3 metody, 15 punktów) oraz TF-IDF SST-2 (wyjaśnienie liniowe i random, 5 punktów). Wszystkie targety, run_id, etykiety, offsety i wartości metryk były zgodne. Raport `results/method_comparison_verification.json` opisuje wyłącznie tę kontrolę integracji na CPU. W przeglądarce sprawdzono obliczenia, stan oczekiwania, rzeczywiste heatmapy/tabelę oraz usunięcie poprzedniego wyniku po edycji tekstu i zmianie datasetu. Podglądy pozostają lokalnie w `results/large/`. Końcowa regresja: 637 testów Pythona przechodzi, 8 testów CUDA pominięto lokalnie; 11 testów nowego endpointu i 14 testów frontendu przechodzi. Build produkcyjny, lint Pythona i git diff --check przechodzą. Lint frontendu nie zgłasza błędów; pozostają trzy wcześniejsze ostrzeżenia Fast Refresh w button/tabs/badge.

## Oczekujące badania

SST-2 ma kompletny zweryfikowany import wyników GPU. Nadal oczekujemy na pełne archiwa XAI PolEmo2, SNLI i CDSC-E oraz ich walidację/import. Ta integracja nie przydzielała GPU, nie zmieniała zamrożonych ZIP-ów i nie zastępuje oczekujących analiz. Pełna strona wierności, artefakty, e-SNLI i ablacje mają osobne blokady.
