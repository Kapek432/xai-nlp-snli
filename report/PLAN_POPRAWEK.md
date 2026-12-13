# Plan poprawek raportu końcowego

Zakres obejmuje wszystkie uwagi z przeglądu raportu na branchu `cleanup/trim-notebooks`. Poprawki korzystają z zapisanych wyników. Raport zachowuje informację o tym, kiedy dany wynik pochodzi z pierwotnego protokołu, a kiedy z porównania po kontroli zbieżności IG.

## Metodologia i interpretacja

- [x] Ujednolicić opis SHAP w przeglądzie, metodologii i dodatku. Rozróżnić usuwanie słów przy budowie wyjaśnienia oraz usuwanie lub maskowanie przy ocenie wierności.
- [x] Doprecyzować RQ3 i RQ4. Pierwsze dotyczy związku atrybucji z reakcją na podmianę przesłanki, drugie opisowego porównania badanych konfiguracji EN i PL. Dopasować odpowiedzi i język hipotez do zakresu testów.
- [x] Uzupełnić odpowiedź RQ2 o analityczne przypadki testowe LIME i SHAP oraz zakres tych testów. Uruchomić odpowiednie testy IG, LIME i SHAP.
- [x] Zdefiniować konsekwentnie próg i liczbę wybranych pozycji w comp. i suff. Dodać krótki przykład z obliczeniami 60 i 5 p.p.
- [x] Skrócić powtórzenia w dyskusji, wyeksponować selekcję długości w PolEmo2 i spójnie opisać audyt podziału SST-2.
- [x] Rozpocząć każdą odpowiedź RQ1-RQ4 i podsumowanie H1-H4 bezpośrednim wnioskiem. Rozdzielić oba wyniki H2 oraz ocenę rankingu i mechanizmu w H3.

## Wyniki, tabele i wykres

- [x] Pod głównym nagłówkiem każdego eksperymentu pokazać wyniki końcowe i wskazać wersję IG, próbę oraz próg w kluczowych podpisach. Zestawić 94/96 i 68/70 w opisie H1 z wyjaśnieniem różnicy prób. Przenieść szczegółowe historyczne tabele H1 i e-SNLI do dodatków.
- [x] Dodać tabelę końcowego e-SNLI na 197 parach z wartościami i przedziałami z zapisanego podsumowania. Pokazać osobny sparowany kontrast najwyższego średniego IoU z przeliczonym IG.
- [x] Dodać tabelę czasu i wierności metod na SNLI. Oznaczyć 10 wejść walidacyjnych na Tesli T4 oraz osobne 250 par testowych, próg i wersję IG.
- [x] Dodać wykres reakcji na perturbację wybranych słów przesłanki i hipotezy. Pokazać oba średnie spadki oraz sparowaną różnicę z przedziałem 95%, osobno dla obu zbiorów i obu strategii.

## Redakcja i odbiór

- [x] Dodać spis treści. Ujednolicić nagłówki accuracy i macro-F1 oraz skalę procentową w tabelach jakości modeli. Doprecyzować podpis mapy liczby pierwszych miejsc.
- [x] Ujednolicić kolejność, etykiety i czytelność legend krzywych wierności w dodatku.
- [x] Dopracować podpisy, przykłady i liczebności w dodatkach. Dodać przewodnik po repozytorium i aplikacji z trzema zrzutami działającego interfejsu.
- [x] Sprawdzić odwołania w całym raporcie i doprecyzować odsyłacze do aplikacji, testów metod XAI, porównania uwagi z IG-50 oraz wyników ablacji i RQ1.
- [x] Zweryfikować nowe liczby względem JSON/CSV, skompilować PDF, sprawdzić odwołania, obejrzeć wszystkie zmienione tabele i wykresy oraz wykonać `git diff --check`. Zaznaczyć każdy wykonany punkt i zapisać wyniki sprawdzeń.


## Wynik weryfikacji

- 87 testów IG, LIME i SHAP przeszło. Ruff potwierdził poprawność i format generatora.
- Sprawdzono 14 wierszy e-SNLI wraz z przedziałami IoU, sparowany kontrast LIME względem IG po kontroli, siedem wierszy czasów i wierności SNLI, cztery sparowane różnice NLI oraz wynik 68 z 70 dla H1. Porównano też liczby w tabelach modeli przed przeliczeniem na procenty i po nim.
- Raport skompilowano w osobnym katalogu z plików projektu. Końcowy PDF ma 63 strony, a dodatki oznaczenia A-G. Sprawdzono spis treści, układ nowych tabel i ilustracji oraz cele wszystkich 106 odwołań wewnętrznych. Kompilacja zakończyła się bez ostrzeżeń.
- `git diff --check` przeszedł.
