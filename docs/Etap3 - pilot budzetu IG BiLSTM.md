# Etap 3 - pilot budżetu IG dla architektury B

## Wynik

Wykonano cztery wcześniej ustalone przypadki z PAD, seed 42 i limitem 8192 ocen gradientu na każde całkowanie, zamiast 2048. Dwa przypadki CDSC-E B/fastText przeszły pełne pierwotne kryteria. Krótki SNLI B/GloVe zatrzymał się na budżecie dokładniejszego całkowania, a długi SNLI B/GloVe przekroczył niezmieniony limit 180 sekund. Nie było błędów wykonania.

Większy budżet rozwiązał dwa konkretne niepowodzenia estymatora, ale nie uzasadnia globalnej zamiany limitu 2048 na 8192 ani powtarzania całej macierzy 540 przypadków. Protokół nie został przyjęty. Oryginalne 339 sukcesów i 201 niepowodzeń pozostają zapisane bez zmian.

## Co pozostało stałe

Zachowano checkpointy, wersje bibliotek/platformę, wejścia val, baseline PAD, klasę celu wybraną na oryginale, maski, float64, lokalną kontrolę zupełności oraz tolerancje 1e-4 i 1e-5 z siatkami początkowymi 16 i 32 przedziałów. Te same progi błędu sumy, stabilności tokenów, pochodnych i zgodności oryginalnego logitu nadal obowiązują. Limit czasu 180 sekund obejmuje proces workera z importami, kontrolą wejść i ładowaniem modelu. Zmieniono tylko maksymalną liczbę ocen gradientu na całkowanie.

Wybór czterech przypadków zamrożono przed pomiarem w [planie pilota](../results/bilstm_ig_budget_pilot_plan.json): po dwa skrajne rangi długości istniejącej kohorty dla CDSC-E B/fastText i SNLI B/GloVe, zawsze seed 42 i PAD. To eksploracyjna kalibracja po wynikach poprzedniej walidacji, nie losowa próba ani niezależne potwierdzenie skuteczności na całej populacji.

## Porównanie z limitem 2048

- `cdsc_e--bilstm--b--fasttext`, 12 tokenów: 11.08 s przy 2048 -> 27.88 s przy 8192; spełnia pełne kryteria. Dokładniejsze całkowanie: błąd estymowany L1 0.000141077 -> 9.97034e-06, 5245 ocen, zakończenie `tolerance_met`, błąd sumy -2.62015e-09 logitu.
- `cdsc_e--bilstm--b--fasttext`, 62 tokenów: 36.70 s przy 2048 -> 84.66 s przy 8192; spełnia pełne kryteria. Dokładniejsze całkowanie: błąd estymowany L1 0.000112284 -> 9.97003e-06, 4289 ocen, zakończenie `tolerance_met`, błąd sumy 2.91567e-07 logitu.
- `snli--bilstm--b--glove`, 7 tokenów: 11.13 s przy 2048 -> 30.26 s przy 8192; nie spełnia pełnych kryteriów. Dokładniejsze całkowanie: błąd estymowany L1 0.000303714 -> 1.21089e-05, 8189 ocen, zakończenie `evaluation_budget`, błąd sumy -6.67646e-07 logitu.
- `snli--bilstm--b--glove`, 111 tokenów: wcześniej 87.83 s z nieosiągniętą tolerancją; przy większym budżecie timeout po 180.04 s. Nie uzyskano kompletnego wyniku dwóch całkowań. To obserwacja ucięta limitem czasu, nie zmierzony pełny czas ani dowód niemożności zbieżności przy większym limicie.

Najkrótsze CDSC-E potrzebowało 5245 ocen dla tolerancji 1e-5, a najdłuższe 4289. Długość tekstu sama nie przewiduje trudności całki. Ten wynik pokazuje, że limit 2048 był za mały dla tych dwóch przypadków, bez dowodzenia tego dla pozostałych wariantów i seedów.

Dla krótkiego SNLI estymowany błąd wyniósł około 1.21089e-5 przy wymaganym 1e-5, po 8189 ocenach. Mimo błędu sumy około -6.68e-7 logitu pozostał niespełniony warunek zbieżności. Nie zaokrąglamy go do sukcesu i nie zmieniamy kryterium po wyniku.

Dla długiego SNLI worker nie zwrócił pełnego wyniku przed timeoutem; nie ma podstaw do raportowania dokładności drugiego całkowania ani kosztu jego ukończenia. Pilot ma jeden timeout, podczas gdy poprzednia pełna kampania 540 przypadków nie miała timeoutów. Są to dwa odrębne eksperymenty.

## Wniosek i dalsze postępowanie

Nie zwiększamy limitów dla całej macierzy. Dalsza praca powinna dotyczyć ograniczonego porównania reguł całkowania lub jawnego, praktycznego wariantu kryteriów dokładności i stabilności przy ustalonym koszcie. Każda taka zmiana wymaga odrębnego protokołu i kontroli na stałej próbce; nie przepisuje oryginalnych werdyktów. Nie zakładamy, że inna reguła na pewno rozwiąże problemy funkcji z załamaniami pochodnej.

Nie powtarzano treningów i nie zmieniono żadnych wag ani produkcyjnego IG. Dwa sukcesy nie oznaczają gotowości CDSC-E B dla wszystkich embeddingów, baseline i seedów, a dwa niepowodzenia SNLI nie dowodzą niepoprawności klasyfikatora. W pełnym raporcie XAI trzeba zachować informację o pokryciu, niepowodzeniach i koszcie.

## Odtworzenie i weryfikacja

```bash
uv run --no-sync python scripts/pilot_bilstm_ig_budget.py --prepare --run
uv run --no-sync python scripts/analyze_bilstm_ig_budget_pilot.py
```

Pomiary zapisano poza Git w `results/large/bilstm_ig_budget_pilot/<pilot_id>/`. Każdy przypadek ma oddzielny wynik i hash w indeksie, a manifest wiąże wybrane oryginalne wyniki 2048, źródła, runtime i plan. Ponowne uruchomienie po zakończeniu nie wykonało żadnego workera; bajty wszystkich czterech wyników pozostały identyczne. Zmienione źródła lub środowisko blokują użycie istniejącego planu.

- [Pełne porównanie czterech przypadków](../results/bilstm_ig_budget_pilot_analysis.json).
- [Dowód integralności i braku ponownych obliczeń](../results/bilstm_ig_budget_pilot_verification.json).
- [Kontroler pilota](../scripts/pilot_bilstm_ig_budget.py).
- [Skrypt analizy](../scripts/analyze_bilstm_ig_budget_pilot.py).

Kontrole kodu: 45 passed, Ruff i git diff --check. Selekcja testowa wymusza dokładnie dwa zadeklarowane modele, seed 42, skrajne rangi kohort i wyłącznie PAD. Wyniki bazowe oraz wszystkie poprzednie źródła pozostały zgodne z zamrożonym planem.

[Odrębny pilot Gaussa-Legendre’a](Etap3%20-%20pilot%20Gaussa%20IG%20BiLSTM.md) zakończono: 4/4 przypadki spełniły nowe robocze kontrole, bez timeoutów. Kryterium estymatora Simpsona 1e-5 nie dotyczy stałej reguły; wcześniejszych werdyktów nie przepisano. Kolejny krok to walidacja kandydata na 90 przypadkach B ze wszystkimi seedami i wariantami, bez zmiany kohorty val.
