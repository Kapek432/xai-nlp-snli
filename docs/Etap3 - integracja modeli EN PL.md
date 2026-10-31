# Etap 3 - własne modele EN/PL w eksploratorze

Eksplorator udostępnia wszystkie 12 własnych checkpointów Transformerów: po trzy seedy 42/43/44 dla SST-2, SNLI, PolEmo2.0-IN i CDSC-E. Rozszerzenie korzysta z dotychczasowego API i adapterów siedmiu metod; nie wprowadza drugiej implementacji XAI. Konfiguracja wskazuje konkretne checkpointy z `results/transformer_training_local_import.json`, a ich metadane potwierdzają dataset, klasę modelu fine_tuned, kanoniczną kolejność etykiet i odrębny run_id.

## Wybór modeli

- SST-2: `distilbert_sst2`, `distilbert_sst2_seed43`, `distilbert_sst2_seed44`.
- SNLI: `distilbert_snli`, `distilbert_snli_seed43`, `distilbert_snli_seed44`.
- PolEmo2.0-IN: `herbert_polemo2`, `herbert_polemo2_seed43`, `herbert_polemo2_seed44`.
- CDSC-E: `herbert_cdsc_e`, `herbert_cdsc_e_seed43`, `herbert_cdsc_e_seed44`.

W aplikacji wybierz język, sentyment lub NLI, a następnie model z opisanym seedem. Wszystkie modele mają dostępne IG, gradient × input, occlusion, random, LIME, SHAP i attention rollout. Budżety, semantyka kolorów, wybór top-k i lokalne uruchomienie są opisane w [instrukcji integracji SST-2](Etap3%20-%20integracja%20SST2%20w%20aplikacji.md). Wagi są lokalne i pozostają poza gitem; ich brak nadal oznacza niedostępny model.

PolEmo ma cztery klasy: negative, positive, neutral, ambiguous. SNLI i CDSC-E mają entailment, neutral, contradiction. Dla NLI przesłanka i hipoteza są osobnymi polami, a atrybucje zachowują osobne segmenty i offsety względem tekstu każdego pola. Model pełnej pary wymaga obu segmentów. Kierunek przygotowania CDSC-E w danych pozostaje B jako przesłanka i A jako hipoteza; aplikacja nie zamienia pól miejscami. Historyczne baseline'y tylko hipoteza pozostają osobnymi modelami, nie są wariantami pełnych Transformerów.

Etap 2 oznaczono jako zakończony, a etap 3 jako bieżący. Następnie wdrożono [rzeczywiste porównanie metod i comp/suff pojedynczego przykładu](Etap3%20-%20porownanie%20metod%20w%20aplikacji.md). Pełny dashboard wierności, artefakty i ablacje nadal mają osobne blokady.

## Dowody działania

Testy HTTP na małych rzeczywistych Transformerach sprawdzają dla każdego dodatkowego zbioru predykcję oraz siedem metod. Kontrolują kanoniczne etykiety, run_id, oba segmenty NLI i zgodność fragmentów tekstu wskazanych przez offsety, w tym polskie znaki. Rejestr konfiguracji ma 12 odrębnych ścieżek checkpointów. Test jawnej blokady modelu nadal korzysta z osobno zablokowanej funkcji, niezależnie od domyślnej dostępności rodzin.

Lokalny przebieg na CPU wczytał dziewięć dodatkowych własnych checkpointów i sprawdził ich predykcje. Dla seeda 42 każdego zbioru wykonał siedem metod, razem 21 wyjaśnień. Wyniki mają zgodne nazwy klas, run_id, segmenty, poprawne offsety i skończone ważności. Raport `results/en_pl_api_ui_verification.json` dotyczy wyłącznie kontroli integracji na krótkich wejściach; nie jest wynikiem pełnej ewaluacji jakości ani pomiarem kosztu badań.

W przeglądarce sprawdzono własny HerBERT PolEmo2 z IG dla tekstu z polskimi znakami i czterema prawdopodobieństwami oraz HerBERT CDSC-E z osobnym podświetleniem P/H. Przełączenie zadania usuwało poprzedni wynik. Podglądy lokalne: `results/large/polemo2_api_ui.jpg` i `results/large/cdsc_e_api_ui.jpg`. Niezależny przegląd nie wykazał błędów przypisania checkpointów, seedów ani etykiet. Końcowa regresja: 626 testów Pythona przechodzi, 8 testów CUDA pominięto lokalnie; 57 testów API i 10 testów frontendu przechodzi. Build produkcyjny i lint Pythona przechodzą. Lint frontendu nie zgłasza błędów, pozostają trzy wcześniejsze ostrzeżenia Fast Refresh w button/tabs/badge.

## Wyniki GPU pozostają oczekujące

Integracja modeli treningowych nie oznacza ukończenia ich ewaluacji XAI. SST-2 ma pełny zweryfikowany import wyników. PolEmo2 nadal ma częściowe kopie CLI; SNLI i CDSC-E nadal czekają na odebranie kompletu. Po otrzymaniu archiwów wracamy do kontroli 39 zadań badawczych, osobnego pilota i kontekstu wykonania, następnie importu i analizy metod. Ta praca nie uruchamiała nowych sesji Colaba i nie zmieniała zamrożonych ZIP-ów.
