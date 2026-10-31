# Etap 3 - własne SST-2 i XAI w aplikacji

Eksplorator udostępnia trzy własne fine-tuningi DistilBERT SST-2: `distilbert_sst2` (seed 42), `distilbert_sst2_seed43` i `distilbert_sst2_seed44`. Ścieżki w konfiguracji wskazują checkpointy zaimportowane z treningów, a nie wcześniejszy prototyp z Hugging Face. Nazwy klas pozostają w kolejności negative/positive. API zwraca `run_id` checkpointu w predykcji i wyjaśnieniu. Modele ładują się lokalnie na CPU, dopiero po pierwszym użyciu; duże wagi pozostają poza gitem i muszą być dostępne na danym komputerze.

## Uruchomienie

W katalogu projektu uruchom API oraz frontend w osobnych terminalach:

```bash
uv run --no-sync uvicorn api.main:app --reload
```

```bash
npm --prefix web run dev
```

W eksploratorze wybierz Angielski, Sentyment, SST-2, model z wybranym seedem i metodę. Następnie wpisz tekst lub wybierz przykład i użyj przycisku Wyjaśnij. Interfejs korzysta z istniejącej obsługi predykcji, pozycji słów i podświetleń Unicode. Wąski widok zawija przycisk odświeżania modeli do następnego wiersza.

## Metody i interpretacja

API ma rzeczywiste adaptery IG, gradient × input, occlusion, random, LIME, SHAP i attention rollout. Korzystają z dotychczasowych implementacji badawczych. IG używa Captum, 50 kroków, domyślnego baseline PAD, logitu i sumy atrybucji podsłów; LIME ma 500 perturbacji, SHAP budżet 2049, a metody losowe seed 101. Batch perturbacji to 8. To jedna konfiguracja wyjaśnienia pojedynczego wejścia, nie pełna ewaluacja ani automatyczne uruchomienie eksperymentu Colab. Dla dłuższych tekstów LIME i SHAP mogą wymagać więcej czasu, co sygnalizuje interfejs.

Top-k ogranicza wyłącznie wyświetlane słowa po obliczeniu wyjaśnienia, według największej wartości bezwzględnej ważności. Nie zmienia definicji rankingu signed w eksperymentach comp/suff. Pozycje dotyczą oryginalnego tekstu; powtarzające się słowa zachowują odrębne wystąpienia. Obcięcie wejścia przez model nadal jest raportowane przy predykcji.

Zielony i czerwony służą atrybucjom ze znakiem, odpowiednio wspierającym i przeciwnym przewidzianej klasie. Attention rollout ma niebieską skalę i jawnie opisuje rozkład uwagi, niezależny od klasy. Random ma szarą skalę i opis losowego punktu odniesienia. Kolory tekstu oraz wykresu używają tej samej semantyki; nie interpretujemy dodatnich wartości attention/random jako wsparcia klasy.

Rejestr kontroluje obecność podstawowych plików checkpointu, odświeża cache po zmianie jego wewnętrznych plików i zamienia błędy wczytywania na HTTP 503. Operacje na współdzielonym modelu oraz tokenizatorze, łącznie z kontrolą pokrycia wejścia, są serializowane. Obsługę pozostałych datasetów rozszerzono następnie na wszystkie własne checkpointy: [integracja EN/PL](Etap3%20-%20integracja%20modeli%20EN%20PL.md). Następnie wdrożono [rzeczywiste porównanie metod i comp/suff pojedynczego przykładu](Etap3%20-%20porownanie%20metod%20w%20aplikacji.md). Pełny dashboard wierności, artefakty i ablacje nadal mają osobne blokady.

## Weryfikacja i dalszy zakres

Testy HTTP używają rzeczywistego małego Transformera i wszystkich siedmiu implementacji metod: sprawdzają etykiety, offsety, top-k, pochodzenie runu, zmiany plików checkpointu, blokadę tokenizatora i brakujące/uszkodzone pliki. Osobna kontrola działającego lokalnego API wczytała wszystkie trzy własne checkpointy i obliczyła siedem wyjaśnień dla krótkiego tekstu. Raport `results/sst2_api_ui_verification.json` opisuje wyłącznie tę kontrolę techniczną, nie wynik badań jakości. W przeglądarce zweryfikowano wybór modelu, predykcję, IG oraz rollout z właściwą legendą i kolorami; podgląd jest lokalnie w `results/large/sst2_api_ui_rollout.jpg`.

Końcowa regresja: 601 testów Pythona przechodzi, 8 testów CUDA pominięto lokalnie; 10 testów frontendowych przechodzi, build produkcyjny przechodzi. Lint frontendu nie zgłasza błędów; zachowano trzy istniejące ostrzeżenia Fast Refresh w komponentach `button.tsx`, `tabs.tsx` i `badge.tsx`. Pełny zakres planu spotkania 3 nadal obejmuje kolejne integracje, porównania i materiały.

**Oczekujące wyniki GPU:** PolEmo2, SNLI i CDSC-E wymagają kompletnych wyników XAI oraz ich walidacji/importu. Częściowe ZIP-y nie zamykają eksperymentów. Po ich otrzymaniu wracamy do sprawdzenia manifestów, kompletności pilota i 39 zadań, zgodności kontekstu oraz analizy metod. SST-2 ma już kompletny zweryfikowany import i analizę; bieżąca integracja aplikacji nie wymaga ponownego liczenia tych wyników.
