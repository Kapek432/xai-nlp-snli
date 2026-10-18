# BiLSTM PL i materiały na spotkanie 2

Cel: trening BiLSTM scratch dla PolEmo/CDSC ze zgodnością dotychczasowych checkpointów, odtwarzalny notebook Colab oraz spójna prezentacja, harmonogram i raport EN/PL. Zakres zaakceptowany w rozmowie 19.10.2026.

- [x] Neutralne tryby text/pair w BiLSTM, dataset_id w checkpointach, testy roundtrip i zgodności EN.
- [x] Wspólny zweryfikowany odczyt splitów PL; osobny trening BiLSTM PL z historią, selekcją na macro-F1, raportem długości i osobną publikacją.
- [x] Notebook Colab GPU i instrukcja pobrania/importu modeli oraz pełnych przebiegów, bez automatycznego uruchamiania niegotowych modeli w UI.
- [x] Rejestr modeli PL, metryki API i jawna informacja o obcięciu wejścia; smoke test małych modeli, bez udawania pełnych wyników.
- [x] Aktualizacja harmonogramu, dokumentacji LaTeX/bibliografii i prezentacji na 26.10: rzeczywiste TF-IDF PL, stan BiLSTM oraz plan do 09.11/23.11.
- [x] Testy, niezależny review, kompilacja trzech PDF i wizualna kontrola; commit na bieżącym branchu.

Pomiary przed implementacją (train/val, tokenizer BiLSTM): PolEmo max_len=128 obcina 44,37%/43,71% tekstów, max_len=256 obcina 7,25%/6,64%. CDSC mieści się w 128 tokenach w obu splitach. Przyjmujemy 256 dla PolEmo, 128 dla CDSC; wybór nie korzysta z testu.

Pełny trening jest odrębny od testu poprawności. Żaden smoke run nie będzie opublikowany jako model do prezentacji ani wpisany do tabeli wyników badawczych.

Ukończono kod i materiały 19.10.2026. Użytkownik wybrał samodzielny pełny trening w Colabie; wyników GPU jeszcze nie ma. Pakiet wejściowy ma ok. 4,1 MB i jest w results/large/polish_colab_input.zip. Weryfikacja: 84 testy backendu, 8 frontendu, ruff i build UI przeszły; lint UI zgłasza trzy dotychczasowe ostrzeżenia Fast Refresh. Notebook: 6 komórek kodu przechodzi kontrolę składni, pełnego wykonania Colab nie przeprowadzano. Niezależny przegląd kodu nie znalazł konkretnych regresji. Skompilowano i sprawdzono wizualnie raport (16 stron), harmonogram (3) i slajdy (38); fonty Unicode usuwają brak polskich znaków w raporcie/harmonogramie. Beamer zachowuje ostrzeżenia nullfont/ICC z motywu, bez zaobserwowanych ubytków w renderze. Historyczny snapshot prezentacji zachowano, aktualny obejmuje EN i TF-IDF PL, a status BiLSTM PL jest jawnie oczekujący.
