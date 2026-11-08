# Etap 3 - trwały postęp przez Colab CLI

`scripts/run_colab_xai_cli.py` wykonuje kontrolę CUDA, walidacyjny pilot i pełne 39 zadań dla wybranego zbioru przez zainstalowany Google Colab CLI. Jeden lokalny proces prowadzi obliczenia aż do ukończenia. Nie trzeba powtarzać komórek notebooka. Zakres prób, metod, budżetów i seedów pozostaje taki jak w zamrożonych paczkach wejściowych.

Kopie są przechowywane na komputerze, bez wymagania Google Drive: `results/large/xai_cli/<dataset>/<input_id>/`. Domyślnie po maksymalnie 20 minutach obliczeń kontroler zatrzymuje własną grupę procesów, czeka na zakończenie writerów, eksportuje aktualny postęp i pobiera zweryfikowaną kopię. Następny fragment uruchamia automatycznie. Eksport, zatrzymanie procesów i transfer zajmują dodatkowy czas, więc 20 minut nie jest gwarantowanym odstępem zegarowym między ukończonymi kopiami.

## Uruchomienie

Google Colab CLI jest zainstalowany osobno od zależności projektu. W terminalu w katalogu repozytorium można najpierw sprawdzić wejście i docelową ścieżkę zapisu, bez kontaktowania się z Colabem:

```bash
uv run --no-sync python scripts/run_colab_xai_cli.py --dataset polemo2 --plan
```

Następnie utwórz nazwaną sesję z GPU dostępnym na swoim koncie i uruchom kontroler:

```bash
colab new -s xai-polemo2 --gpu T4
uv run --no-sync python scripts/run_colab_xai_cli.py --dataset polemo2 --session xai-polemo2
```

Pierwsze polecenie przydziela zasób Colaba. Kontroler korzysta wyłącznie z jawnie wskazanej istniejącej sesji: sam nie przydziela kolejnych GPU ani nie kupuje jednostek. Jeśli konto nie ma dostępnego GPU, obliczenia nie ruszą; CLI nie omija przydziałów ani limitów. Dla kolejnych zbiorów zmień dataset i nazwę sesji na `snli`/`xai-snli` albo `cdsc_e`/`xai-cdsc-e`. SST-2 jest już odebrane i zaimportowane.

Po zakończeniu albo świadomym zakończeniu korzystania z danej sesji zwolnij jej zasoby:

```bash
colab stop -s xai-polemo2
```

Kontroler nie zatrzymuje całej VM automatycznie, ponieważ korzysta z istniejącej sesji, która może służyć także do inspekcji wyników. Nie uruchamiaj dwóch kontrolerów tego samego inputu na różnych komputerach przeciw tej samej VM.

## Kopie i wznowienie

W terminalu po każdym udanym zapisie pojawia się ścieżka ZIP-a, kompletność oraz liczba ukończonych zadań pilota i badań. `latest.json` wskazuje dwie ostatnie zweryfikowane kopie w `snapshots/`. Nazwy ZIP-ów są ich SHA-256. Nowa kopia jest promowana dopiero po sprawdzeniu manifestu, sum wszystkich plików i zgodności inputu; uszkodzony lub niekompletny transfer nie zastępuje dobrej kopii. Rotacja nie usuwa kopii z większym postępem: sprawdzane są także zachowane przykłady nieukończonych jobów, a nie tylko liczba ukończonych zadań.

Po utracie VM i ponownym udostępnieniu GPU utwórz nową nazwaną sesję i wykonaj ponownie to samo polecenie kontrolera. Z tego samego domyślnego katalogu odczyta najnowszy ZIP, prześle wejście i postęp, zainstaluje zależności oraz zweryfikuje odtworzenie przed kontynuacją. Jeśli projekt w tej samej VM jest nadal gotowy, zachowa jego nowszy stan i nie odtworzy na nim starszej kopii. Jeżeli VM ma mniej zapisanych przykładów niż ostatnia lokalna kopia, kontroler odmówi zastąpienia tej kopii; wznowienie w świeżej VM pozwala odtworzyć pełny lokalny postęp.

Jeżeli masz ZIP pobrany wcześniej z notebooka, zaimportuj go przy pierwszym uruchomieniu do pustego magazynu:

```bash
uv run --no-sync python scripts/run_colab_xai_cli.py --dataset polemo2 --session xai-polemo2 --restore /sciezka/polemo2_xai_progress.zip
```

Oryginalny plik pozostaje zachowany. Przy kolejnych uruchomieniach pomiń `--restore`; kontroler wybierze własną najnowszą kopię. Pełny ZIP wyników również można zaimportować; kompletne wyniki są rozpoznawane lokalnie bez wykonywania kolejnych obliczeń. Dla alternatywnego miejsca zapisu użyj `--backup-dir`; ten sam katalog trzeba wskazywać przy wznowieniach.

Krótszy odstęp roboczy można ustawić przez `--minutes 10`. Opcja `--max-slices 1` kończy lokalny kontroler po jednej zapisanej kopii i służy do krótkiej kontroli działania, a nie wymuszonego ręcznego dzielenia całych badań.

## Ręczna zmiana zalogowanego konta

Ta procedura służy zmianie prawidłowo używanego konta, np. z osobistego na uczelniane. Colab wprost zabrania używania wielu kont do obchodzenia ograniczeń dostępu lub zużycia zasobów: [oficjalne zasady](https://research.google.com/colaboratory/faq.html). Nie traktujemy zmiany konta jako sposobu odnawiania przydziału GPU. Po wyczerpaniu przydziału należy poczekać na dostępność zasobów albo skorzystać z uprawnionego dodatkowego przydziału.

1. Poczekaj na komunikat zapisanej kopii w lokalnym kontrolerze. Zatrzymaj kontroler przez `Ctrl+C`; nie jest to potwierdzenie zatrzymania VM.
2. Sprawdź aktywne sesje przez `colab sessions`. Zakończ sesje eksperymentu obsługiwane na dotychczasowym koncie, np. `colab stop -s xai-polemo2`. Zmiana logowania sama nie zatrzymuje maszyn. Jeżeli obsługujesz także inne sesje, uwzględnij je przed przeniesieniem konfiguracji; kopia zachowuje ich metadane, ale nowa konfiguracja ich nie zawiera.
3. Zachowaj całą dotychczasową konfigurację CLI w nowym prywatnym katalogu i uruchom ponowne logowanie:

```bash
colab_login_backup="$(mktemp -d "$HOME/.config/colab-cli-login.XXXXXX")"
mv "$HOME/.config/colab-cli" "$colab_login_backup/config"
colab --auth oauth2 usage
```

Kopia obejmuje zapis logowania i metadane sesji, więc nowe konto nie korzysta ze starych zapisów sesji. Polecenia nie usuwają wcześniejszej konfiguracji. Nie publikuj ani nie przesyłaj katalogu kopii konfiguracji, ponieważ zawiera poświadczenia. Wykonuj je dopiero po zakończeniu procesów CLI korzystających ze starej konfiguracji.

4. Otwórz wyświetlony link i wybierz właściwe konto Google. Jeżeli przeglądarka wybiera inne konto, otwórz link w oknie prywatnym. Kod autoryzacji wklej wyłącznie do terminala.
5. `colab usage` odczyta stan nowo zalogowanego konta. Lokalne ZIP-y postępu w repozytorium pozostają na komputerze; ta procedura ich nie przenosi ani nie usuwa. Ewentualne wznowienie nadal wymaga zgodnego inputu, typu GPU i wersji środowiska, zgodnie z poprzednią sekcją.

Instrukcja dotyczy domyślnej autoryzacji OAuth2 w zainstalowanym Colab CLI 0.7.5. Autoryzacja `--auth adc` korzysta z osobnych poświadczeń Google Cloud i nie jest przełączana tą procedurą.

## Zgodność i ograniczenia

Wrapper jest przesyłany poza rozpakowanym projektem. Nie zmienia kodu wewnątrz wejściowego ZIP-a, jego manifestu ani definicji eksperymentów. W nowym środowisku przy wznowieniu przypina wersje bibliotek z kopii; wymaga również zgodnego Pythona i dostarczonego Torcha CUDA, którego nie podmienia automatycznie. Kontynuacja wymaga tego samego typu GPU i pozostałego kontekstu numerycznego. Niezgodność zatrzymuje obliczenia, zamiast mieszać konteksty lub cicho przeliczać od początku.

Transfer odbywa się w częściach po 32 MiB, ponieważ klient Contents API w Colab CLI buforuje pojedynczy plik w pamięci. Nazwy części zależą od sumy całej paczki i indeksu, więc ponowne uruchomienie w tej samej VM rozpoznaje zachowane fragmenty. Kontroler oblicza ich sumy po stronie VM, pomija poprawne części, zastępuje uszkodzone i sprawdza każdy nowo wysłany fragment przed kolejnym. Gotowy ZIP jest ponownie używany dopiero po weryfikacji całej sumy. Po usunięciu VM pliki transferu znikają, więc nowa VM nadal wymaga przesłania wejścia i lokalnego ZIP-a postępu. Starsze części o losowych nazwach, utworzone przez poprzednią wersję kontrolera, nie są rozpoznawane przez nowe wznowienie. Każda część oraz cały ZIP mają własne sumy kontrolne. Logi transportu i kontrolera są lokalnie w `logs/`; logi faz XAI znajdują się również wewnątrz odebranych ZIP-ów. Aktualna autoryzacja CLI pozostaje w jego własnej konfiguracji; skrypty projektu nie odczytują plików poświadczeń, a komunikaty CLI są oczyszczane z parametrów uwierzytelniających przed zapisaniem diagnostyki. Pojedynczy transfer części ma lokalny limit pięciu minut; długie wykonanie kodu ma osobny limit.

Komputer z lokalnym kontrolerem musi działać i mieć połączenie z siecią. Zamknięcie terminala, uśpienie laptopa lub zerwanie połączenia może zatrzymać pobieranie. Po skasowaniu VM można odzyskać pracę tylko do ostatniej ukończonej kopii na komputerze; bieżący fragment, eksport lub transfer mogą przepaść. `Ctrl+C` w lokalnym kliencie nie stanowi potwierdzenia zatrzymania zdalnej pracy; zdalny wrapper ma własny limit fragmentu, a stan sesji można sprawdzić przez CLI.

Błąd fazy zapisuje możliwy częściowy postęp, po czym zatrzymuje kontroler. Nie ponawia automatycznie błędu parametrów, OOM ani wyczerpanego przydziału. Gdy zdalne wykonanie nie zwróci świeżego potwierdzenia odbioru, starszy ZIP nie zostanie uznany za nowy wynik tylko dlatego, że CLI zakończył się kodem zero.

## Powtarzające się zerwanie wysyłania

Błędy `Broken pipe` i późniejsze `404/401` wystąpiły podczas przesyłania wejścia PolEmo2, zanim rozpoczęto odtwarzanie wyników. Ostatnia analizowana próba zakończyła się przy części 31/41, po około 12 minutach transferu; późniejsza kontrola serwera potwierdziła brak aktywnej sesji. Logi nie wskazują powodu usunięcia VM i nie dowodzą wyczerpania limitu GPU, wygaśnięcia tokena ani konkretnego timeoutu. Nie należy automatycznie tworzyć kolejnych sesji w pętli. Aby obejrzeć stan tej samej aktywnej sesji w interfejsie Colaba, użyj `colab url -s xai-polemo2 --open` i odczytaj komunikaty przeglądarki; polecenie nie tworzy drugiej VM. Nie jest to gwarancja utrzymania sesji ani mechanizm obchodzenia jej limitów. Wznawianie zweryfikowanych fragmentów usuwa powtarzanie całego transferu w zachowanej VM, ale nie gwarantuje utrzymania sesji. W razie powtórzenia problemu alternatywą jest istniejący notebook Colaba z odtworzeniem lokalnego ZIP-a postępu, po sprawdzeniu zgodności środowiska.

## Weryfikacja

Testy obejmują prawdziwe procesy CPU z przerywaniem grupy, wyjście lidera przy pozostającym workerze, zgodność istniejącego eksportera/odtworzenia, fragmentację plików, uszkodzone części, obcy input, nieaktualne potwierdzenie, rotację kopii, regresję postępu wewnątrz joba i zachowanie ostatniej kopii przy utracie transportu. Fixture CUDA jest syntetyczną kontrolą formatu, nie dowodem wykonania GPU. Kontrole wejść przez `--plan` nie uruchamiają VM. Rzeczywisty test na sesji CPU Colaba przeszedł dla pliku 2 MiB: cztery wysłane części, złożenie po stronie VM, świeże potwierdzenie i identyczny hash pobranego pliku. Sesję zakończono. Większa próba wysłała dwa fragmenty po 32 MiB i zweryfikowała złożenie 64 MiB na VM, ale pobieranie zablokował błąd DNS adresu runtime; nie uznajemy tej próby za zakończony transfer dużego pliku. Nie wykonano pełnej instalacji zamrożonego projektu i przebiegu nowego kontrolera na GPU. Dowód i ograniczenia: `results/xai_cli_transport_verification.json`.

Po poprawce wznawiania transferu pełna regresja: 588 testów przechodzi, 8 testów CUDA lokalnie pominiętych. Workflow CLI ma 17 przechodzących testów, w tym wznowienie po przerwanym uploadzie, ponowne użycie gotowego archiwum i odrzucenie uszkodzonych fragmentów. Ruff zmienionych modułów/testów i git diff --check bez błędów. Nowe wznowienie transferu sprawdzono lokalnie, bez nowej próby na VM; nie potwierdza to usunięcia przyczyny kończenia sesji przez Colab. Wcześniejszy raport bazowej wersji: `results/xai_cli_workflow_verification.json`.

Dokumentacja CLI: [oficjalne repozytorium](https://github.com/googlecolab/google-colab-cli), [wykonywanie kodu i timeout](https://github.com/googlecolab/google-colab-cli/blob/main/docs/02_execution_and_interactive.md), [transfer plików](https://github.com/googlecolab/google-colab-cli/blob/main/docs/03_file_management.md).
