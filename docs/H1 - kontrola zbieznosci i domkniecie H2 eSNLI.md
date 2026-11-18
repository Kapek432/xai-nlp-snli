# H1 z kontrolą zbieżności oraz powtórzenie H2 i e-SNLI

H2 i e-SNLI przeliczono z zaakceptowanym nowym logitem IG. Wyniki są w `results/transformer_ig_audit_h2.json` oraz `results/transformer_ig_audit_esnli.json`. Surową uwagę H2 policzono ponownie na CPU z tych samych wag; historyczny rollout i adnotacje e-SNLI pozostają stałe. Wszystkie kontrasty wykorzystują identyczne zaakceptowane ID obu stron, z jawnymi wykluczeniami. H2 obejmuje SST-2 i SNLI oraz trzy checkpointy, e-SNLI jeden checkpoint i 197 par. Średnie IoU starego i nowego IG w e-SNLI wynoszą po 21,10%, a przedział zmiany jest zerowy. Jakościowa interpretacja H2 również pozostaje: wynik zależy od signed/absolute i zadania.

```bash
uv run python -m scripts.analyze_ig_audit_agreement
```

## Nowy przebieg H1

H1 wymaga nowych atrybucji przy zmienionym baseline i agregacji. Notebook `notebooks/11_colab_h1_convergence.ipynb` używa paczki `results/large/h1_convergence_input.zip`: cztery oryginalne checkpointy seed 42, dokładnie te same 96 testowych wejść (po osiem na klasę), referencje historyczne i średnie embeddingi policzone wyłącznie na treningu. To osobna paczka; wcześniejsza paczka głównego audytu nie zawiera tych wejść i baseline'ów.

1. Wgraj `h1_convergence_input.zip` na MyDrive albo do `MyDrive/xai_h1_convergence/input`.
2. Otwórz notebook 11 na Colabie z GPU. Wykonaj konfigurację i przygotowanie; sumy kontrolne paczki są weryfikowane.
3. Zaznacz zbiory do wykonania. Pilot i główna pętla wykonują tylko zaznaczone. Każdy dataset można liczyć w odrębnej sesji; nie uruchamiaj tego samego datasetu równolegle.
4. Pełny przebieg obejmuje 672 warunki: 96 wejść razy siedem konfiguracji. Przerwanie wymaga najwyżej powtórzenia aktualnego przypadku. Przy wznowieniu log wskazuje `resumed` zamiast `computed`; kod, paczka i kontekst obliczeniowy muszą być zgodne.
5. Po ukończeniu czterech zbiorów wykonaj podsumowanie i eksport. Pobierz `h1_convergence_outputs_<czas>.zip` z `MyDrive/xai_h1_convergence`. Eksport najpierw kopiuje dane lokalnie, pokazuje postęp i sprawdza ZIP także po zapisaniu na Drive.

Konfiguracje to PAD/logit/suma, zero, średni embedding treningowy, średnia podsłów, maksimum podsłów, prawdopodobieństwo i signed_max wymiarów embeddingu. Każda przechodzi osobną drabinę Gaussa 32/64/128/256/512/1024/2048 z kryteriami głównego audytu. Pełne wektory słów są zachowane na każdym poziomie, więc odbiór może ponownie sprawdzić kryteria. Signed_max nadal nie zachowuje zupełności po redukcji; błąd sumy kontroluje pełny tensor IG.

Dla każdego wariantu odtwarzane jest także 50 kroków pierwotnej reguły midpoint. Pozwala to oddzielić wpływ konfiguracji od dokładności na identycznych zaakceptowanych wejściach. Historyczna siatka 16/32/64/128 kroków pozostaje diagnostyką liczby kroków; nowy eksperyment zastępuje arbitralny wybór jednego limitu drabiną z kryteriami, nie interpretuje pojedynczego stałego limitu jako gwarancji zbieżności. Kontrasty wariant-minus-referencja wykorzystują przecięcie akceptacji obu ustawień. Wyniki dla różnych kontrastów mogą dotyczyć różnych podzbiorów i nie wolno porównywać ich jako jednej wspólnej populacji bez kontroli ID. Wykluczenia, liczebności i zmiany top-20 są zapisywane jawnie; przedziały są punktowe i warunkowe względem checkpointu 42.

Pełny przebieg GPU H1 wykonano i odebrano 2026-11-18. Wszystkie 672 warunki są kompletne, kryteria spełniło 527. Lokalnie odtworzono podsumowanie oraz ponownie wyliczono kryteria z zapisanych wektorów słów na kolejnych poziomach. Raport zawiera wyniki H1, H2 i e-SNLI po kontroli numerycznej oraz zachowuje historyczne zestawienia jako osobne wyniki.

## Odbiór H1 i wykonane wyniki

Oryginalny ZIP `h1_convergence_outputs_20261118T205011968711Z.zip` zachowano w Downloads. Zweryfikowane dane znajdują się w `results/large/h1_convergence_received/20261118`. Dowód integralności i zgodności paczki to `results/h1_convergence_import_verification.json`, lokalne podsumowanie to `results/h1_convergence_summary.json`, a selekcję według klas i długości oraz kontrolę odtworzenia zapisano w `results/h1_convergence_analysis.json`.

Referencja PAD/logit uzyskała akceptację dla 16/16 SST-2, 23/24 SNLI, 15/32 PolEmo2 i 18/24 CDSC-E. Zmiana redukcji na najsilniejszy wymiar zmieniła top-20 w 68/70 wspólnie zaakceptowanych przypadków. Comp. malało we wszystkich ośmiu porównaniach średnich; trzy punktowe przedziały leżą poniżej zera. Dla zero minus PAD efekty comp. delete nie mają jednego kierunku, a wszystkie cztery przedziały obejmują zero. Przecięcia akceptacji w PolEmo2 mają tylko 10-15 wejść; wnioski dotyczą selektywnych podzbiorów i jednego checkpointu, bez korekty za wielokrotność.

Przy progu 20% odtworzone 50 kroków wybierało te same zestawy słów co historyczny przebieg; największa różnica metryk wyniosła 0,0013 p.p. Przy progu 10% jeden przypadek signed_max PolEmo2 jest wrażliwy na niemal remisujące ważności dwóch słów między CPU i GPU, z różnicą metryki do 33,10 p.p. Oddzielny wynik `results/h1_rounding_diagnostic.json` dokumentuje odtworzenie historycznego wyboru na CPU. To ograniczenie twardego top-k przy niskiej precyzji granicy rankingu, nie dowód wpływu samej liczby kroków. Nowe kontrasty z wariantem 50 kroków wykorzystują jego odtworzenie w tym samym nowym środowisku GPU.

Odtwarzanie z odebranych plików:

```bash
uv run python -m scripts.summarize_h1_convergence --root results/large/h1_convergence_received/20261118/full --output results/h1_convergence_summary.json
uv run python -m scripts.analyze_received_h1
uv run python -m scripts.diagnose_h1_rounding
uv run python report/analysis/h1_convergence_tables.py
```

Generator dodatku przepisuje wszystkie sparowane kontrasty obu miar i perturbacji z lokalnego podsumowania. Nie łączy danych checkpointu 42 z seedami innych eksperymentów. Starsza siatka stałych 16/32/64/128 kroków pozostaje historyczną diagnostyką, a nie zestawem dodatkowych konfiguracji uznanych za numerycznie zaakceptowane.
