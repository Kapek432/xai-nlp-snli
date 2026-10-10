---
tags:
data: 2026-10-06
ostatnia_aktualizacja: 2026-10-10
---
# Szczegółowy plan realizacji projektu (wersja 2)

Plan jest ułożony wokół wystąpień (harmonogram, potem trzy raporty i oddanie). Każdy etap ma zadania i kryterium "gotowe", czyli co musicie mieć na wystąpienie. Tygodnie są orientacyjne i zależą od tego, kiedy wypada wasza grupa.

## Pomysł projektu

**Tytuł roboczy:** Wyjaśnialność sieci neuronowych przetwarzających język naturalny: porównanie metod XAI i wykrywanie artefaktów w zbiorze SNLI.

Projekt łączy dwie warstwy:

1. **Porównanie metod** (Integrated Gradients, LIME, SHAP, attention rollout oraz proste punkty odniesienia) na trzech modelach i dwóch zadaniach, oceniane ilościowo przez wierność (comprehensiveness, sufficiency).
2. **Artefakty hipotezy** Sprawdzenie, czy wyjaśnienia potrafią ujawnić to, czego model faktycznie używa. Przypadek testowy to artefakty hipotezy w SNLI: model NLI może klasyfikować częściowo na podstawie samej hipotezy. Mierzymy to ważnościami z wyjaśnień i weryfikujemy niezależnym testem interwencyjnym (podmiana przesłanki).

**Pytania badawcze:**

- RQ1. Która metoda XAI jest najbardziej wierna dla którego modelu i zadania, i jak bardzo wynik zależy od sposobu usuwania słów w metryce?
- RQ2. Czy implementacje metod są poprawne? (test na modelu liniowym o znanych atrybucjach, test zupełności własnej implementacji IG, zgodność z Captum)
- RQ3. Czy udział hipotezy w wyjaśnieniach NLI przewiduje, że model ignoruje przesłankę?

**Dlaczego to spełnia wymogi przedmiotu:** gruntowny przegląd (RQ1), kilka podejść i ścisłe wskazanie najlepszego (RQ1), znajomość zasad działania metod (własny IG, RQ2).

## Status

- [x] Harmonogram, cel i zakres: gotowe, wersja 2 do przeniesienia do dokumentu LaTeX (`harmonogram.tex`) i uzgodnienia z prowadzącym.
- [x] Literatura zebrana: lista źródeł, `literatura.bib`, szablon notatki (`szablon_notatki.md`).
- [ ] Setup repozytorium: do wykonania przez agenta (Etap 0, specyfikacja poniżej).
- [ ] Czytanie literatury i notatki: w toku, równolegle z implementacją.

## Zmiany względem wersji 1

| Obszar             | Wersja 1                         | Wersja 2                                                                                   |
| ------------------ | -------------------------------- | ------------------------------------------------------------------------------------------ |
| Sentyment          | SST-2 lub IMDB                   | tylko SST-2 (krótkie zdania, wykonalne SHAP i LIME)                                        |
| Polski             | opcjonalny na końcu              | poza zakresem                                                                              |
| Dodatki            | zgodność z e-SNLI i stabilność   | stabilność domyślnie, e-SNLI tylko jeśli zaznaczone słowa są dostępne (decyzja w Etapie 1) |
| Punkty odniesienia | losowe ważności, wagi baseline'u | plus occlusion i gradient x input, wagi baseline'u jako test poprawności                   |
| Metryki            | comprehensiveness, sufficiency   | plus dwie strategie usuwania słów, przedziały ufności (bootstrap)                          |
| IG                 | Captum                           | własna implementacja + Captum, test zupełności                                             |
| NLI                | samo porównanie metod            | plus analiza artefaktów hipotezy                                                           |
| Para zdań w NLI    | decyzja w Etapie 2               | decyzja w Etapie 1                                                                         |

## Decyzje projektowe (stałe założenia)

|Obszar|Decyzja|
|---|---|
|Zadania|analiza sentymentu oraz NLI|
|Zbiory danych|SST-2 oraz SNLI z e-SNLI|
|Modele|baseline (TF-IDF + regresja logistyczna), BiLSTM (CNN jako zamiennik, jeśli IG na LSTM sprawi problemy), transformer (DistilBERT, ewentualnie BERT-base)|
|Dodatkowy baseline NLI|TF-IDF + regresja logistyczna tylko na hipotezie (diagnostyka artefaktów)|
|Metody XAI|Integrated Gradients (własna implementacja i Captum), LIME, SHAP, attention rollout (tylko transformer)|
|Punkty odniesienia XAI|losowe ważności, occlusion (usuwanie po jednym słowie), gradient x input, wagi baseline'u|
|Ocena|rdzeń: wierność (comprehensiveness, sufficiency) z dwiema strategiami usuwania; wkład własny: analiza artefaktów w SNLI; dodatek: stabilność (lub e-SNLI)|
|Para zdań w NLI|domyślnie perturbacje w obu zdaniach (potrzebne do pomiaru udziału hipotezy), perturbacja samej hipotezy jako ablacja; do potwierdzenia w Etapie 1|
|Podział pracy|propozycja poniżej, do uzgodnienia|

**Propozycja podziału pracy** (do uzgodnienia, tak by obie osoby znały wszystkie metody):

- Osoba A: dane, modele bazowe i LSTM, własny IG i test zupełności, analiza artefaktów.
- Osoba B: fine-tuning transformera, LIME, SHAP, attention rollout, metryki wierności i bootstrap.
- Wspólnie: literatura (podział po grupach prac), dokumentacja, demo, wzajemne przeglądy kodu.

## Etap 0: start (przed pierwszym wystąpieniem)

Setup repozytorium wykonuje agent według specyfikacji poniżej. Ręcznie zostaje dostęp do GPU i podpięcie remote'a.

### Specyfikacja setupu dla agenta

**Cel:** repozytorium, w którym po sklonowaniu i instalacji zależności działa prototyp end-to-end (jeden model, dwie metody XAI, kilka zdań), a reszta projektu ma gotowe miejsce w strukturze.

**Struktura katalogów:**

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── configs/            # config.yaml: ziarna, ścieżki, rozmiary podzbiorów, strategia usuwania słów
├── data/               # raw/ i processed/ (poza gitem)
├── models/             # checkpointy (poza gitem)
├── common/             # wspólny interfejs i narzędzia
│   ├── interface.py    # predict_proba(teksty), klasa Explanation
│   ├── words.py        # agregacja ważności z podsłów do słów (suma, średnia, max)
│   └── seed.py         # ustawianie ziaren
├── explain/            # ig.py (backend own | captum), lime_expl.py, shap_expl.py, attention.py, occlusion.py, grad_x_input.py
├── eval/               # faithfulness.py, agreement.py, stability.py, artifacts.py
├── notebooks/          # 00_prototype.ipynb
├── results/            # małe pliki CSV z wynikami (w gicie), duże pliki i wykresy poza gitem
├── tests/              # test_words.py, test_ig.py (szkielet)
├── docs/               # decisions.md: dziennik decyzji metodologicznych z datami
└── report/             # LaTeX
    ├── sections/       # wstep, stan_wiedzy, cel_zakres, metodologia, wyniki, dyskusja, wnioski
    └── notes/          # notatki z artykułów (szablon_notatki.md)
```

**Zadania agenta:**

1. Utworzyć strukturę powyżej, `.gitignore` (dane, checkpointy, `__pycache__`, `.ipynb_checkpoints`).
2. Przygotować `requirements.txt` z przypiętymi wersjami: PyTorch, Transformers, Datasets, scikit-learn, Captum, `lime`, `shap`, NumPy, Pandas, Matplotlib, Jupyter. Podać w README wersję Pythona. Wersje zweryfikować przez faktyczną instalację.
3. Napisać `common/interface.py`:
    - protokół modelu z metodą `predict_proba(teksty) -> ndarray` (dla NLI wejściem jest para premisa-hipoteza),
    - klasę `Explanation` przechowującą listę par (słowo, ważność), informację o przynależności słowa do premisy lub hipotezy (dla NLI) oraz metadane (metoda, model, zadanie).
4. Napisać `common/words.py`: agregacja ważności z podsłów do słów (domyślnie suma, opcje: średnia i max) wraz z testami jednostkowymi na kilku przykładach z tokenizacji WordPiece. Tokeny specjalne (`[CLS]`, `[SEP]`, `[PAD]`) oznaczać jawnie i dać opcję ich wykluczenia.
5. Dodać szkielety (funkcje z docstringami, bez pełnej logiki) dla modułów w `explain/` i `eval/`, tak aby sygnatury zgadzały się z interfejsem. W `explain/ig.py` przewidzieć parametr `backend="own" | "captum"`, a w `eval/faithfulness.py` parametr `removal` (`"delete"`, `"mask"`).
6. Przygotować `notebooks/00_prototype.ipynb`:
    - wczytać gotowy checkpoint DistilBERT wytrenowany na SST-2 z Hugging Face Hub (np. `distilbert-base-uncased-finetuned-sst-2-english`),
    - wyjaśnić 5-10 zdań przez Integrated Gradients (Captum) i LIME,
    - wyświetlić podświetlenia słów obok siebie,
    - zmierzyć czas wyjaśnienia jednego zdania każdą metodą.
7. Napisać szkielet LaTeX-a w `report/`: `main.tex` z sekcjami z listy, pakiety jak w dokumencie harmonogramu (polski, `booktabs`, `hyperref`, `amsmath`), bibliografia z `literatura.bib`. Dokument musi się kompilować.
8. Napisać `README.md`: opis projektu, struktura, instalacja, jak uruchomić prototyp, jak skompilować raport.
9. Utworzyć `docs/decisions.md` z pierwszymi wpisami (decyzje z tabeli powyżej).

**Ograniczenia dla agenta:**

- Nie pobierać dużych zbiorów (SNLI i pełnych checkpointów własnych modeli) w ramach setupu. Prototyp korzysta tylko z gotowego małego modelu.
- Nie implementować pełnej logiki metod XAI i metryk, to zadania Etapów 2 i 3.
- Nie zmieniać decyzji projektowych z tabeli powyżej.
- Wpisy w `literatura.bib` oznaczone `SPRAWDZIC` zostawić bez zmian.

**Gotowe, gdy:** na czystym środowisku `pip install -r requirements.txt` kończy się sukcesem, notebook prototypu wykonuje się od początku do końca, testy `common/words.py` przechodzą, a `report/main.tex` się kompiluje.

**Po stronie zespołu:** dostęp do GPU (Colab), remote repozytorium, przegląd tego, co zrobił agent.

## Etap 1: fundament (do wystąpienia 2, ok. tyg. 5-6)

**Literatura** (od razu, bo od tego zaczyna się dokumentacja):

- start od przeglądów (Madsen et al.) i prac wzorcowych dla porównania metod (Atanasova et al.), oryginalne prace o Integrated Gradients, LIME, SHAP, attention rollout i ERASER czytajcie wtedy, gdy implementujecie daną metodę,
- przegląd z linku w temacie (Saleem et al., 2022) dotyczy metod globalnej interpretacji, a my używamy metod lokalnych. W stanie wiedzy omówcie tę różnicę i uzasadnijcie wybór,
- dyskusja "czy attention to wyjaśnienie?" (Jain i Wallace, Wiegreffe i Pinter, Bastings i Filippova),
- **nowe:** artefakty w zbiorach NLI (Gururangan et al. 2018, Poliak et al. 2018, McCoy et al. 2019 o heurystykach w NLI) oraz krytyka metryk opartych na usuwaniu słów (problem danych poza rozkładem, np. Hooker et al. o ROAR),
- jedna notatka na artykuł w `report/notes/` według szablonu, po 3-4 pracach z jednej grupy akapit syntezy.

**Dane:**

- SST-2 i SNLI z e-SNLI, wczytane przez Hugging Face Datasets,
- SST-2: etykiety testowe w GLUE są ukryte, więc zdefiniujcie podział: część zbioru treningowego jako walidacja, zbiór walidacyjny GLUE (872 zdania) jako test (zweryfikować na początku),
- podział train/val/test, kontrola rozkładu klas,
- SNLI ma ponad 500 tys. par, więc od razu zaplanujcie podzbiór do treningu i stały podzbiór testowy do wyjaśnień (np. 1000 przykładów, stratyfikowany po etykiecie), usuńcie przykłady bez etykiety,
- SHAP stosujcie na mniejszym stałym podzbiorze (np. 200-300 przykładów), czas zmierzcie przed decyzją,
- dla e-SNLI sprawdźcie, w jakiej postaci dostępne są zaznaczone słowa (według wstępnych informacji wersja z Hugging Face może zawierać tylko wyjaśnienia tekstowe, a zaznaczenia są w oryginalnym repozytorium e-SNLI). Wynik zapiszcie w `docs/decisions.md` i na jego podstawie zdecydujcie o dodatku (stabilność domyślnie, e-SNLI jeśli zaznaczenia są dostępne).

**Modele bazowe:**

- TF-IDF + regresja logistyczna dla obu zadań. Dla NLI osobne cechy premisy i hipotezy, trafność będzie wyraźnie niższa niż dla sentymentu i to jest oczekiwane,
- **nowe:** TF-IDF + regresja logistyczna tylko na hipotezie dla NLI. Ten model jest diagnostyczny: różnica trafności względem modeli pełnych mówi, ile daje przesłanka, a jego najsilniejsze współczynniki to znane artefakty,
- BiLSTM (lub CNN) na embeddingach, wytrenowany dla obu zadań, dla NLI wejście jako para zdań rozdzielona znacznikiem,
- zapis modeli, ziaren losowych i metryk (accuracy, F1).

**Decyzje metodologiczne do podjęcia i zapisania w `docs/decisions.md`:**

- sposób obsługi pary zdań w NLI (domyślnie perturbacje w obu zdaniach),
- domyślny baseline w IG (np. `[PAD]` w miejscu słów, z zachowanymi tokenami specjalnymi),
- strategie usuwania słów w metrykach wierności (usunięcie tokenu oraz `[MASK]`),
- wybór BiLSTM lub CNN.

**Pierwsze wyjaśnienie:** wagi regresji dla baseline'u. Dla modelu liniowego dokładne atrybucje to współczynnik razy wartość TF-IDF, i to jest punkt odniesienia (ground truth) dla testów poprawności metod w Etapie 2.

**Gotowe, gdy:** na wystąpieniu pokazujecie przegląd literatury, wyniki modeli bazowych (w tym baseline'u tylko na hipotezie) i przykład wyjaśnienia z wag.

## Etap 2: transformer i metody XAI (do wystąpienia 3, ok. tyg. 9-10)

**Transformer:**

- fine-tuning DistilBERT (potem BERT-base, jeśli czas pozwoli) dla obu zadań,
- kontrola poprawności: trafność powinna wyraźnie przewyższać modele bazowe. Gdyby fine-tuning się przeciągał, awaryjnie użyjecie gotowych checkpointów z Hugging Face Hub, ale lepiej mieć własne.

**Wspólny interfejs** (szkielet już w repo po Etapie 0):

- jedna funkcja `predict_proba(teksty)` dla każdego modelu,
- jeden format wyniku wyjaśnienia: lista par (słowo, ważność) z oznaczeniem premisa/hipoteza,
- **jednolita granularność na poziomie słów**: transformer działa na podsłowach, LIME na słowach, więc ważności podsłów trzeba agregować do słów (`common/words.py`). Bez tego metod nie da się uczciwie porównać.

**Metody:**

- Integrated Gradients: **własna implementacja** na warstwie embeddingów (LSTM i transformer) oraz Captum do porównania. Ważność tokenu to suma po wymiarze embeddingu (opcjonalnie norma L2),
- LIME (`LimeTextExplainer`), działa na wszystkich modelach,
- SHAP z maskerem tekstowym, wolniejszy, więc stosujcie go na podzbiorze,
- attention rollout dla transformera,
- punkty odniesienia: occlusion, gradient x input, losowe ważności,
- dla NLI: perturbacje w obu zdaniach zgodnie z decyzją z Etapu 1, ablacja z samą hipotezą.

**Testy poprawności metod (RQ2):**

- test analityczny IG: dla $F(x) = x_1 x_2$ z bazą $0$ oczekujemy $\mathrm{IG}_1 = \mathrm{IG}_2 = x_1 x_2 / 2$; dla modelu liniowego $\mathrm{IG}_i = w_i (x_i - x'_i)$,
- zupełność IG: błąd $\left|\sum_i \mathrm{IG}_i - (F(x) - F(x'))\right|$ w funkcji liczby kroków $m$ (np. 10, 50, 100, 300), wykres do dokumentacji,
- zgodność z Captum przy tych samych ustawieniach (ten sam baseline, cel i liczba kroków): maksymalna różnica bezwzględna, korelacja rang, nakładanie się top-$k$,
- odtwarzanie dokładnych atrybucji modelu liniowego przez IG, LIME i SHAP (korelacja rang ze współczynnikami baseline'u),
- uwaga praktyczna: IG na LSTM z cuDNN wymaga obejścia (wyłączenie cuDNN lub tryb treningowy bez dropoutu).

**Metryki wierności** (według ERASER), dla top-$k$ słów $r_k$:

$$\text{comp}_k = p(\hat{y} \mid x) - p(\hat{y} \mid x \setminus r_k), \qquad \text{suff}_k = p(\hat{y} \mid x) - p(\hat{y} \mid r_k)$$

- uśrednienie po kilku wartościach $k$ (np. 1, 5, 10, 20, 50%),
- **dwie strategie usuwania** (usunięcie tokenu oraz `[MASK]`), wyniki podawane dla obu, bo usunięcie słów tworzy teksty spoza rozkładu treningowego,
- losowe ważności, occlusion i gradient x input jako punkty odniesienia. Jeśli metoda nie bije losowości, coś jest nie tak,
- przedziały ufności przez bootstrap, bez wniosków z różnic w granicach szumu.

**Gotowe, gdy:** wszystkie metody działają na wszystkich modelach dla przynajmniej jednego zadania, testy poprawności przechodzą (w tym zupełność IG i zgodność z Captum) i macie pierwsze liczby wierności.

## Etap 3: pełne eksperymenty (do wystąpienia 4, ok. tyg. 12)

- Pełna macierz: modele × metody × zadania na stałych podzbiorach testowych, z kilkoma ziarnami tam, gdzie metoda jest losowa.
- Tabele i wykresy wierności (krzywe w funkcji $k$), z przedziałami ufności.
- Czas działania każdej metody, bo to istotna cecha praktyczna.
- **Analiza artefaktów w SNLI (RQ3):**
    - udział hipotezy w wyjaśnieniu, z wykluczeniem tokenów specjalnych: $$M_H = \frac{\sum_{i \in H} |a_i|}{\sum_{i \in H \cup P} |a_i|}$$ oraz średnia ważność na słowo osobno dla hipotezy i przesłanki ($\bar{a}_H$, $\bar{a}_P$), bo hipoteza jest krótsza,
    - porównanie najważniejszych słów hipotezy z największymi współczynnikami baseline'u tylko na hipotezie (korelacja rang, nakładanie się top-$k$),
    - **test interwencyjny:** podmiana przesłanki na losową z innego przykładu (kilka losowań na przykład), analizowana **osobno dla każdej etykiety**. Najczystszy jest dla wynikania, gdzie dobry model powinien zmienić predykcję. Dla sprzeczności i neutralności brak zmiany bywa poprawny, bo losowa przesłanka opisuje zwykle inną scenę. Dodatkowo ciągła miara wrażliwości na przesłankę, uśredniona po $R$ losowych przesłankach: $\Delta_{\text{prem}} = p(\hat{y} \mid P, H) - \frac{1}{R}\sum_{r=1}^{R} p(\hat{y} \mid P'_r, H)$. Następnie AUROC, w którym $M_H$ przewiduje niską wrażliwość na przesłankę,
    - podział na przykłady łatwe i trudne (według pewności baseline'u tylko na hipotezie) i porównanie trafności oraz $M_H$,
    - baseline NLI z osobnymi cechami jest tu punktem kontrolnym (powinien być niemal niewrażliwy na przesłankę).
- **Ablacje:** agregacja podsłów do słów (suma, średnia, max), baseline w IG (`[PAD]`, `[MASK]`, zero), wyjście modelu (logit czy prawdopodobieństwo), liczba kroków IG.
- **Dodatek (jeden, zgodnie z decyzją z Etapu 1):**
    - stabilność: korelacja rang ważności po drobnych zmianach tekstu oraz zmienność LIME i SHAP między uruchomieniami,
    - albo zgodność z e-SNLI: porównanie top-$k$ słów z ludzkimi podświetleniami (np. precision@k), jeśli zaznaczenia są dostępne; także ludzki udział hipotezy do porównania z $M_H$.
- Analiza: która metoda dla którego modelu i zadania wypada najlepiej, gdzie zawodzi i dlaczego. W dyskusji omówić okrężność oceny (LIME i SHAP opierają się na maskowaniu, więc są faworyzowane przez metryki oparte na usuwaniu słów).

**Gotowe, gdy:** macie kompletne wyniki i wstępne wnioski, a dokumentacja ma szkielet z wypełnionymi sekcjami o danych i metodologii.

## Etap 4: oddanie projektu (ostatnie 3 zajęcia)

- Dokumentacja w LaTeX-ie w formie zbliżonej do artykułu: wstęp, stan wiedzy, cel i zakres, metodologia i dane, wyniki, dyskusja, wnioski.
- Weryfikacja `literatura.bib` (wpisy oznaczone `SPRAWDZIC`).
- Uporządkowany kod z README: jak uruchomić i odtworzyć wyniki (skrypty generujące tabele z `results/`).
- Demo: np. notebook lub prosta aplikacja, w której wpisuje się zdanie (lub parę zdań dla NLI) i widać podświetlenia z różnych metod obok siebie, wraz z udziałem hipotezy w wyjaśnieniu.
- Prezentacja końcowa.
- Wnioski końcowe i kierunki rozwoju: np. rozszerzenie na polski (PolEmo2.0, CDSC-E) w kolejnym semestrze, jeśli projekt będzie kontynuowany.

## Ryzyka i jak je ograniczyć

- **SHAP i LIME są wolne.** Stały, niewielki podzbiór testowy i wcześniejszy pomiar czasu (prototyp z Etapu 0 daje pierwszy pomiar).
- **Fine-tuning się przeciąga.** Mniejszy model lub podzbiór danych, awaryjnie gotowy checkpoint.
- **Niespójna granularność tokenów.** Wspólny interfejs i agregacja do słów od początku, nie na końcu.
- **Metryki oparte na usuwaniu słów są stronnicze** (dane spoza rozkładu, okrężność wobec LIME i SHAP). Dwie strategie usuwania, jawna dyskusja ograniczeń, punkty odniesienia.
- **Analiza artefaktów jest zbyt interpretacyjna.** Sam udział hipotezy $M_H$ niczego nie dowodzi, więc obowiązkowy jest test interwencyjny (podmiana przesłanki), a wnioski formułujemy ostrożnie ("zależność od hipotezy", nie "oszukiwanie"). Test interwencyjny jest zakłócony tym, że losowa przesłanka często legalnie daje sprzeczność lub neutralność, dlatego analizujemy go osobno dla każdej etykiety.
- **Brak zaznaczonych słów e-SNLI w dostępnej wersji.** Decyzja w Etapie 1, domyślnie stabilność.
- **IG na LSTM (cuDNN).** Zarezerwować czas, w razie problemów zamiennik CNN.
- **Zbyt szeroki zakres.** Polski poza zakresem, jeden dodatek zamiast dwóch, SHAP na podzbiorze.
- **Dokumentacja na ostatnią chwilę.** Piszcie sekcje na bieżąco, po każdym etapie.
- **Kod wygenerowany przez agenta.** Przeczytajcie go i uruchomcie testy, zanim zbudujecie na nim kolejne etapy.
- **Zgodność z zasadami przedmiotu.** Zasady mówią o harmonogramie rozpisanym na kolejne zajęcia i prezentacji na każdych zajęciach. Upewnijcie się u prowadzącego, że harmonogram etapowy wystarcza, albo rozpiszcie etapy na poszczególne zajęcia.