# Pierwsze wyniki TF-IDF PL

Stan: 19.10.2026, seed 42, pojedynczy trening każdego wariantu, bez tuningu. Źródło liczb: `results/polemo2_baseline_metrics.csv`, `results/cdsc_e_baseline_metrics.csv`, split `test`.

## PolEmo2.0-IN

- TF-IDF + LR: accuracy **82,69%**, macro-F1 **78,61%**, n=722.
- Klasa większościowa: accuracy **41,55%**, macro-F1 **14,68%**.
- Train/val/test: 5783/723/722. Cztery oryginalne klasy.
- Run: `20261018T223753757158Z-polemo2_baseline_train-b375b4c5`.

## CDSC-E

- TF-IDF para: accuracy **76,0%**, macro-F1 **51,86%**, n=1000.
- TF-IDF tylko hipoteza: accuracy **75,2%**, macro-F1 **44,08%**.
- Klasa większościowa: accuracy **74,4%**, macro-F1 **28,44%**.
- Train/val/test: 8000/1000/1000. Przesłanka B, hipoteza A; [audyt](CDSC-E%20-%20audyt%20kierunku.md).
- Run: `20261018T223939901461Z-cdsc_e_baseline_train-a073cdd4`.

## Interpretacja

TF-IDF PolEmo przewyższa klasę większościową w obu metrykach. W CDSC-E wysoka accuracy baseline'u większościowego wynika z 74,4% neutralności na teście. Porównanie macro-F1 lepiej uwidacznia ograniczenia modeli niż sama accuracy. Zbliżona accuracy pary i hipotezy stanowi motywację dalszych testów, a nie dowód, że model pary ignoruje przesłankę.

To wyniki jednego seedu i konfiguracji domyślnej. Nie oszacowano jeszcze zmienności między treningami ani istotności różnic. Nie porównujemy ich wprost z accuracy SST-2/SNLI jako miary wpływu języka: inne są dane, rozkłady klas i długości tekstów.

Podzbiory wyjaśnień w tych historycznych przebiegach to pilotaż: 200 oraz zagnieżdżone 50 przykładów na dataset. Pełny plan przewiduje osobne wersje do 1000/250, bez zastępowania tych wyników. Do wolniejszych metod XAI w CDSC-E w próbce 50 są tylko trzy sprzeczności — wnioski o tej klasie będą ograniczone.

Pełne raporty klasowe i macierze pomyłek są w `results/<dataset>_baseline_report.json`. Checkpointy i pełne źródła przebiegów pozostają poza Git; małe metryki, raporty i manifesty są w repozytorium. Część daty w run_id jest w UTC; podane wyżej daty opisowe odnoszą się do Europe/Warsaw.
