# Etap 3 - kontrola numeryczna Integrated Gradients

Kontrola obejmuje własną kwadraturę midpoint i Captum na ośmiu lokalnych modelach EN/PL: cztery istniejące BiLSTM oraz własne Transformery SST-2, SNLI, PolEmo2 i CDSC-E z seedem treningu 42. Dodatkowo niezależna funkcja liniowa i funkcja czwartego stopnia mają dokładnie znane atrybucje całkowe. To diagnostyka poprawności implementacji, nie porównanie jakości metod ani oszacowanie zachowania całego zbioru.

## Stałe warunki

Na każdy model przypada jeden pierwszy przykład z istniejącej konfiguracji demonstracyjnej. Teksty nie są wybierane na podstawie błędu IG. Cel stanowi przewidziana klasa oryginalnego wejścia, stała dla wszystkich kroków i backendów. Liczba kroków wynosi 8, 16, 32, 64 i 128; zmienia się tylko dokładność całkowania. Pozostałe ustawienia: baseline PAD, logit klasy docelowej, suma współrzędnych embeddingu i podsłów, midpoint, CPU. To diagnostyczna siatka, nie tuning na zbiorze testowym ani zmiana zamrożonej konfiguracji badań GPU.

Błąd zupełności wynosi `suma surowych IG - (logit wejścia - logit baseline)`. Obliczamy go przed projekcją do słów i przed jakąkolwiek normalizacją wizualną. Wykres pokazuje jego wartość bezwzględną. Tokeny specjalne mają identyczne embeddingi na obu końcach ścieżki; maska i struktura wejścia pochodzą z oryginalnego kodowania. Wykluczenie struktury z wizualizacji nie jest powodem do ponownego liczenia zupełności po normalizacji.

Oddzielna figura porównuje maksymalną bezwzględną różnicę ważności słów own vs Captum. Oba backendy muszą wskazywać te same wystąpienia słów, segmenty i offsety; kontrola zgodności wynosi atol=1e-5, rtol=1e-4. Nie jest to dowód niezależności obu implementacji: mają wspólny model, baseline, strukturę i projekcję słów. Dlatego osobna kontrola analityczna sprawdza również rozwiązanie dokładne. Porównanie native forward z forward od embeddingów ma tę samą tolerancję i jest zapisane w raporcie.

## Jak czytać wykresy

Mniejszy błąd zupełności oznacza dokładniejsze przybliżenie tej całki dla konkretnego wejścia. Zwiększanie liczby kroków nie musi dawać monotonicznej poprawy na modelu neuronowym: nieliniowości i arytmetyka FP32 mogą powodować lokalne wzrosty lub plateau. Zgodność own z Captum przy tym samym małym budżecie nie oznacza małego błędu całkowania. Nie stosujemy arbitralnego progu zupełności do uznawania wyjaśnienia za semantycznie poprawne.

Osie używają skali logarytmicznej kroków i symlog błędu, która zachowuje dokładne zera. Skala części liniowej wynosi 1e-7 dla modeli i 1e-12 dla kontroli analitycznej. W raporcie pozostają surowe wartości, różnica wyjścia i suma atrybucji obu backendów. Dla funkcji liniowej `f(x)=2*sum(x)+1`, wejścia [2,3] i baseline [0,0] dokładne IG wynoszą [4,6]. Dla funkcji `f(x)=2*sum(x^4)+1`, wejścia [1,2] i tego samego zerowego baseline dokładne IG wynoszą [2,32].

## Zaobserwowane wyniki

Dla funkcji liniowej błąd względem dokładnych atrybucji [4,6] i błąd zupełności wyniosły dokładnie zero na całej siatce; oba backendy zwróciły identyczne wyniki. Dla funkcji czwartego stopnia błąd zupełności spadł z 0,265625 przy 8 krokach do 0,00103759765625 przy 128 krokach, z redukcją około czterokrotną po każdym podwojeniu liczby kroków. Ta obserwacja dotyczy analitycznej funkcji gładkiej, nie narzuca monotonicznej zbieżności sieciom.

Na ośmiu rzeczywistych modelach maksymalna różnica słownych atrybucji own/Captum na całej siatce nie przekroczyła 9,54e-7. Największe wartości bezwzględnego błędu zupełności przy 128 krokach wyniosły około 0,000403 dla czterech BiLSTM oraz 0,166174 dla czterech Transformerów. To wartości dla pojedynczych przykładów, nie oszacowania błędu dla zbioru lub rodziny modeli.

HerBERT PolEmo2 pokazuje szczególnie ważne ograniczenie: dla zdania „Bardzo dobry hotel, czysto i wygodnie. Polecam.” podpisany błąd own wynosił około +1,0936, -3,6690, +4,2038, -0,9168 i +0,1662 dla kolejnych 8/16/32/64/128 kroków. Różnica logitu wejście-baseline wynosiła około 6,2067; reszta przy 128 krokach stanowi około 2,68% tej różnicy. W tym przykładzie błąd wyraźnie oscyluje, mimo zgodności own/Captum. Nie uznajemy zgodności backendów za potwierdzenie dostatecznej dokładności całki. Siatka nie zawiera 50 kroków, więc nie stanowi bezpośredniego pomiaru błędu przy budżecie produkcyjnej ewaluacji; ten budżet pozostaje niezmieniony.

## Odtworzenie

```bash
UV_CACHE_DIR=/private/tmp/xai-plan-uv-cache XDG_CACHE_HOME=/private/tmp/xai-cache MPLCONFIGDIR=/private/tmp/xai-matplotlib uv run --no-sync python scripts/verify_ig_models.py
```

Skrypt korzysta z lokalnych wag. Hashuje checkpointy, konfigurację i implementację przed wykonaniem oraz sprawdza je ponownie po kontroli. Zapisuje wersjonowany raport JSON, trzy figury PNG/PDF oraz ZIP z manifestem i sumami plików. Nie nadpisuje wcześniejszych kontroli BiLSTM w `results/ig_verification.json` i nie korzysta z Colaba. Wybór innej siatki przez `--steps` tworzy inną tożsamość kontroli i wymaga rosnących, unikalnych dodatnich liczb całkowitych.

## Pozostały zakres

Kontrola nie obejmuje wszystkich tekstów, seedów treningu, wariantu bi-encodera B ani przyszłych embeddingów GloVe/fastText. Nowe warianty będą wymagały własnego sprawdzenia gradientów i struktur. Wyniki GPU PolEmo2, SNLI i CDSC-E nadal czekają na pełny odbiór, walidację i import; ta diagnostyka CPU nie zastępuje tych eksperymentów.

## Pliki i weryfikacja

- [Paczka trzech figur PNG/PDF i pełnych danych](../results/large/ig-diagnostics--b17f690dc55db72afa624928862a759e177b2b15ad7bd1a4feb24c805ecfd7a2.zip).

- [Błąd zupełności](../results/figures/ig-diagnostics--b17f690dc55db72afa624928862a759e177b2b15ad7bd1a4feb24c805ecfd7a2/ig_completeness_en_pl.png), [zgodność backendów](../results/figures/ig-diagnostics--b17f690dc55db72afa624928862a759e177b2b15ad7bd1a4feb24c805ecfd7a2/ig_backend_parity_en_pl.png), [kontrola analityczna](../results/figures/ig-diagnostics--b17f690dc55db72afa624928862a759e177b2b15ad7bd1a4feb24c805ecfd7a2/ig_analytical_control.png).

- [Surowe wyjaśnienia i metadane](../results/figures/ig-diagnostics--b17f690dc55db72afa624928862a759e177b2b15ad7bd1a4feb24c805ecfd7a2/diagnostics.json), [dowód kontroli](../results/ig_models_verification.json).

Przeszły 644 testy projektu, 8 testów CUDA pominięto lokalnie. Trzy nowe testy obejmują rozwiązanie analityczne, zachowanie targetu i surowej reszty oraz odrzucenie błędnej siatki przed wczytaniem modelu. Lint zmienionego kodu i git diff --check przechodzą. Obejrzano wszystkie trzy figury PNG; PDF zapisano z tych samych figur. Przegląd kodu wykonano samodzielnie, bez niezależnego recenzenta dla tej zmiany.
