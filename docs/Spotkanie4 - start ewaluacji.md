# Spotkanie 4 - start ewaluacji

Ocena wierności Transformerów jest gotowa dla SST-2, PolEmo2.0-IN, SNLI i CDSC-E. Importy w `results/*xai_import_verification.json` obejmują po 39 zadań badawczych z seedami treningu 42/43/44, a główne porównanie korzysta z 250 wspólnych wejść na zbiór. Porównanie BiLSTM B z etapu 3 obejmuje 1170 zapisów na celowo dobranych parach walidacyjnych, z dziewięcioma brakami IG. Przed rozszerzeniem macierzy trzeba ustalić, dla których wariantów BiLSTM protokół IG nadaje się do oceny testowej i które kombinacje można uzupełnić bez ponownego liczenia atrybucji Transformerów.

## Podmiana przesłanki

Pierwszy przebieg RQ3 używa wspólnej próby 250 par z `xai/full_v1` dla każdego zadania. Dla każdej pary zachowujemy hipotezę i pierwotnie przewidzianą klasę. Losujemy pięć różnych przesłanek z pełnej wersjonowanej próby XAI tego samego zbioru, pomijając kopie oryginalnej przesłanki po normalizacji odstępów i wielkości liter. Wszystkie modele dostają te same podmiany w obrębie przebiegu. Zapisujemy średnią różnicę prawdopodobieństwa pierwotnej klasy po podmianach, zachowując wyniki ujemne, oraz podsumowanie według oryginalnej etykiety. Model widzący tylko hipotezę służy za kontrolę techniczną: jego wynik ma wynosić zero z dokładnością numeryczną.

```bash
uv run python -m scripts.evaluate_premise_sensitivity --dataset snli --limit 12
uv run python -m scripts.evaluate_premise_sensitivity --dataset cdsc_e --limit 12
```

Usunięcie `--limit 12` uruchamia pełną wspólną próbę. Raport każdego przebiegu zawiera identyfikatory par, model, etykietę, pierwotnie przewidzianą klasę z jej prawdopodobieństwem i różnicę prawdopodobieństwa. Manifest zapisuje wersję danych, checkpointów, kodu i konfiguracji. Wyniki trafiają do `results/large/premise_sensitivity/<dataset>`, a testy krótkie do osobnego katalogu `premise_sensitivity_smoke`.

Pierwszy zestaw modeli obejmuje TF-IDF dla pary i samej hipotezy, BiLSTM A/B z fastText oraz Transformer z seedem 42 dla obu zbiorów. Zmiana przesłanki może zmienić relację semantyczną pary, więc pomiar opisuje reakcję na interwencję i służy do późniejszego zestawienia z udziałem hipotezy w atrybucjach. Funkcja udziału hipotezy pomija cechy bez segmentu i zwraca brak wyniku, gdy całkowita masa atrybucji wynosi zero.

Zweryfikowano na CPU pierwszy przebieg pełnej wspólnej próby dla SNLI i CDSC-E: po 250 par, pięć modeli i pięć podmian na parę. Zapisano po 1250 rekordów na zbiór. Kontrola TF-IDF widząca wyłącznie hipotezę miała bezwzględną zmianę poniżej 1e-7 w obu zbiorach.

Następny krok to połączenie wyników podmiany z atrybucjami po identyfikatorach przykładów oraz kontrola zgodności klasy docelowej. Potem dojdą grupy według pewności modelu widzącego samą hipotezę, miary związku między atrybucją i reakcją na podmianę, przedziały niepewności oraz widok w aplikacji.
