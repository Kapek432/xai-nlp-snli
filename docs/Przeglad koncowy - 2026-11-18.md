# Przegląd końcowy projektu - 2026-11-18

Przegląd objął końcowy raport, liczby w podsumowaniach wyników, aktualność kohort, zgodność wniosków z metodologią, prezentację na spotkanie 4, plan mówienia i instrukcje odtwarzania. Nie znaleziono nowego problemu merytorycznego wymagającego zmiany wyników eksperymentów. Poprawiono niespójności opisów i odtwarzania wskazane poniżej.

## Wprowadzone poprawki

- Dodatek kohort rozróżnia pierwotne IG-50 od wykonanych kontroli głównej próby oraz H1/H2/e-SNLI/H4 na zaakceptowanych podzbiorach. Opis ograniczeń nie nazywa podzbiorów po selekcji zbalansowanymi według klas.
- Prezentacja zachowuje 33 slajdy i motyw AGH. Zaktualizowano H1 do 68/70 wspólnie zaakceptowanych przypadków zmiany top-20, e-SNLI do n=197, H2 do zaakceptowanych kohort oraz H4 do kontroli długości i klasy. Pozostałe historyczne wykresy i przykłady oznaczono jawnie.
- Plan mówienia i README prezentacji wskazują aktualne źródła liczb. Demonstracja aplikacji jest opisana jako przegląd historycznych eksportów; nowe kontrole nie zostały automatycznie dodane do interfejsu.
- Instrukcja H2/e-SNLI zawiera wymagane argumenty `--task h2` i `--task esnli` oraz listę niezbędnych historii, referencji, checkpointów i dopasowań adnotacji. Eksport UI nie jest przedstawiany jako pełne archiwum badania.
- Katalog importu głównego audytu jest spójny z katalogiem oczekiwanym przez analizy. Instrukcja H1 obejmuje odzyskanie oryginalnych referencji i zweryfikowane rozpakowanie wyników.
- Odbiór H1 przyjmuje `--archive-path`, `--received` i `--input-archive`, więc nie wymaga ścieżki domowej autora. Wykonano odbiór na rzeczywistych danych z tymi argumentami i odtworzono dotychczasowy dowód integralności.
- Instrukcja audytu SST-2 wymaga przywrócenia oryginalnych drzew i weryfikacji ich SHA-256 przed uruchomieniem. Brak lokalnych źródeł nie jest przedstawiany jako ponowne wykonanie ukończonego audytu.

## Weryfikacja

Raport ma 52 strony, prezentacja 33 slajdy. Oba PDF-y przebudowano; sprawdzono układ całego raportu w podglądzie stron oraz szczegółowo zmienione tabele i slajdy. Mechaniczna kontrola 16 plików raportu potwierdziła 60 unikalnych etykiet, rozwiązane odwołania oraz 43 klucze bibliografii bez brakujących wpisów. Nie jest to ponowny audyt pełnej treści wszystkich cytowanych publikacji. Składnia nowych przykładów Python w instrukcjach jest poprawna. Przeszło 67 testów dotyczących H1, H2/e-SNLI, H4, IG, wznowienia i bootstrapu; Ruff oraz `git diff --check` przechodzą.

Kompilacja raportu nie zgłasza nierozwiązanych odwołań ani przepełnień. Motyw Beamera emituje ostrzeżenia o cyfrach w `nullfont`; w sprawdzonych renderach nie zaobserwowano braków widocznej treści i nie zmieniano globalnego motywu. Podsumowania danych, wykluczenia oraz historyczne i nowe wyniki pozostają oddzielone.

## Pozostające ograniczenia badania

Wykluczenia numeryczne IG są systematyczne, a część kontrastów H1 dotyczy małych prób i jednego checkpointu. Przedziały są punktowe i warunkowe; nie stanowią ogólnego rankingu populacyjnego ani dowodu przyczynowego. SST-2 train/val współdzielą źródłowe zdania, a naprawa protokołu wymagałaby nowych podziałów, strojenia i treningów. Te kwestie są jawnie opisane w raporcie; dalsze obliczenia i treningi są osobnym rozszerzeniem projektu.
