# Etap 3 - IG B na słowach i comp/suff

Podłączono zapisane, zaliczone IG do widocznych wystąpień słów oraz istniejących metryk comp/suff. Przetworzono pełny plan 90 diagnostycznych wejść val: 81 ma projekcję i metryki, dziewięć pozostaje niedostępnych ilościowo zgodnie z wcześniejszym werdyktem. Nie liczono ponownie IG, nie zmieniono kryteriów numerycznych ani checkpointów. To kontrolowana ewaluacja diagnostyczna NLI EN/PL, nie pełny eksperyment testowy lub kwalifikacja protokołu dla każdego wejścia.

## Projekcja i zgodność kontekstu

`eval/bilstm_ig_words.py` używa oryginalnego kodowania BiLSTM B, segmentów P/H i offsetów Unicode. Zachowuje osobne wystąpienia identycznych słów, treść OOV oraz obcięte wejścia. Suma jest liczona na surowych atrybucjach bez normalizacji. Separator i padding mają stałą reprezentację na ścieżce PAD; niezerowa masa strukturalna powyżej 1e-12 zatrzymuje projekcję. Suma atrybucji słów musi zgadzać się z sumą zakodowanych pozycji z tolerancją 1e-10. Liczba widocznych słów może być mniejsza od liczby zakodowanych pozycji o separator P/H.

Przed użyciem modelu runner sprawdza hash checkpointu. Projekcja wymaga zgodnych run_id, datasetu, skrótu wejścia, liczby tokenów, architektury B, baseline PAD i score logit. Ponownie sprawdza oryginalnie przewidzianą klasę, a metryki zachowują ten sam target po perturbacji. IG pochodzi z diagnostyki float64; prawdopodobieństwa perturbacji liczy oryginalny checkpoint w float32. Oba typy precyzji są jawnie zapisane w metadanych.

Niezaliczone przypadki zwracają `None` dla wyjaśnienia, wierszy metryk i kontroli końców siatki. Dla nich nie wywołujemy modelu lub funkcji metryki. Surowe, niezaliczone wektory pozostają w diagnostycznym magazynie, a braków nie zastępujemy zerami, inną metodą ani dodatkowym doprecyzowaniem.

## Metryki i zakres wyniku

Plan `results/bilstm_ig_word_metrics_plan.json`, ID `f022efd41cd13699c04cf53e793ee197e06e1c20344aa11d462a0a486e3b4255`, zamraża źródła, kod i ustawienia. Siatka raportowana to 1/5/10/20/50%, ranking signed, suma atrybucji i perturbacje delete oraz mask. Maskowanie używa natywnego znacznika BiLSTM `<unk>`. Ranking wynika z atrybucji logitu, natomiast comp/suff są podpisanymi różnicami prawdopodobieństwa stałej klasy. Ujemne wartości pozostają ujemne. Wspólne offsety i widoczny prefiks uniemożliwiają odsłonięcie wcześniej obciętego sufiksu po usunięciu słów.

Dodatkowe 0% i 100% służą kontrolom i nie rozszerzają pięciopunktowej siatki raportowanej. Dla każdego zaliczonego wejścia i perturbacji sprawdzono comp(0%)=0, suff(100%)=0 i zgodność usunięcia całej widocznej treści z zachowaniem pustego zbioru słów. Łącznie zapisano 162 warunki kontroli końców siatki.

Wynik obejmuje 810 wierszy, każdy zawiera oba wskaźniki: 81 wejść razy dwie perturbacje razy pięć k. Podsumowanie ma 150 warunków wariant/seed/perturbacja/k, z osobnym mianownikiem sześciu zaplanowanych wejść oraz rzeczywistą liczbą dostępnych wyników. Średnie liczymy wyłącznie wewnątrz takich warunków. Nie łączymy seedów, wariantów lub zbiorów w jedną średnią. Wartość `None` pozostaje dostępna jako reprezentacja braku metryki, niezależnie od prawidłowej wartości liczbowej zero.

Próba obejmuje pięć wariantów B na SNLI i CDSC-E oraz seedy 42/43/44. Wejścia dobrano celowo na val do kontroli numerycznej; dostępne metryki opisują tylko zaliczoną podpróbę. Nie podajemy przedziałów ufności ani rankingu metod na podstawie tych sześciu wejść na model. Pełne porównania metod, pozostałe rodziny modeli oraz próby testowe pozostają częścią pierwotnego zakresu projektu.

## Zapis, wznowienie i odbiór

Runner `scripts/evaluate_bilstm_ig_words.py` ma blokadę jednego zapisującego procesu, atomowe pliki i indeks hashy. Wznowienie sprawdza cały zapisany inwentarz przed aktualizacją indeksu, kontekst źródłowy, komplet warunków, target/run, wybór top-k, wartości prawdopodobieństw, obie różnice metryk i kontrole końców siatki. Błąd projekcji lub metryki zatrzymuje pracę; nie zmienia go w dawne niepowodzenie numeryczne IG. Po przerwaniu pozostają zapisane przypadki, a niedokończony przypadek można przeliczyć.

```bash
uv run --no-sync python scripts/evaluate_bilstm_ig_words.py --prepare --run
# Kontrola zapisanych wyników bez nowych obliczeń przypadków:
uv run --no-sync python scripts/evaluate_bilstm_ig_words.py --run --max-new-cases 0
```

Pełne projekcje, offsety i wiersze metryk znajdują się w ignorowanym magazynie `results/large/bilstm_ig_words/<plan_id>/case-<slot>.json`. Mały raport to `results/bilstm_ig_word_metrics_summary.json`; dowód odbioru to `results/bilstm_ig_word_metrics_verification.json`. Dziewięć plików niedostępnych zachowuje jawne przyczyny i wartości `None`.

Odtworzono wszystkie 81 projekcji z oryginalnych checkpointów, kodowania i zapisanych surowych IG; wyjaśnienia były identyczne z zapisanymi. Sprawdzono 810 wierszy metryk i 162 warunki końców siatki oraz niezmienność 90 źródłowych plików diagnostyki. Wznowienie z limitem zero zachowało identyczne pliki, indeks i podsumowanie. Regresja obejmuje 83 przechodzące testy, Ruff i kontrolę białych znaków. Nie wykonywano nowych całek IG, treningów ani obliczeń GPU.

Integracja słów i metryk jest odebrana dla tej diagnostycznej macierzy. Dziewięć braków ilościowych nadal wyklucza deklarację bezwarunkowej gotowości IG B. Kolejny etap porównań wymaga zgodnych ID, targetów i pokrycia dla porównywanych metod; samo ukończenie tego runnera nie zamyka P4 lub pełnej ewaluacji XAI.
