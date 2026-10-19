
## Aktualizacja EN/PL — 19.10.2026

Prezentacja na 26.10.2026 zawiera trzy nowe slajdy: uzasadnienie replikacji PL, dane/modele PL oraz rzeczywiste wyniki TF-IDF. RQ4 dotyczy powtarzalności obserwacji, bez izolowania wpływu języka.

- PolEmo2.0-IN: 4 klasy, 5783/723/722; TF-IDF test accuracy 82,69%, macro-F1 78,61%.
- CDSC-E: B → A, 8000/1000/1000; para 76,0%/51,86%, hipoteza 75,2%/44,08%, majority 74,4%/28,44% (accuracy/macro-F1).
- Seed 42, bez tuningu PL; źródła i run_id w `docs/PL - wyniki TF-IDF.md`. Nie deklarujemy istotności różnic.
- BiLSTM PL: pełne treningi Colab zaimportowane i zweryfikowane 19.10.2026. Test: PolEmo accuracy 77,42%, macro-F1 0,758; CDSC-E 75,70%, 0,604. Seed 42; wybór epoki według walidacji. Szczegóły: [wyniki BiLSTM PL](PL%20-%20wyniki%20BiLSTM.md).
- Limity: PolEmo 256, CDSC 128 tokenów. Długości wybrano na train/val; zachowujemy informację o obcięciu.
- Kolejne spotkania: 09.11 (modele i XAI), 23.11 (oddanie). Porównanie embeddingów scratch/GloVe/fastText i bi-encoder B są obowiązkową częścią kolejnego etapu.
- Pełny zakres kolejnego etapu: cztery osie ablacji, XAI do 1000/250 przykładów, treningi i pełna ewaluacja na 42/43/44 oraz powtórzenia metod losowych 101/102/103. Obecne PL 200/50 i seed 42 to pilotaż.
- Starsze notatki poniżej opisują dotychczasową część EN. Kolejność i aktualny status wyznacza plik `report/prezentacje/spotkanie2/spotkanie2.tex`.

<!-- Aktualizacja 2026-10-17: źródło liczb i identyfikatory runów w Spotkanie2 - outline.md. -->
# Spotkanie 2 — plan mówienia (notatki do slajdów)

Nie skrypt, tylko **punkty**: o czym wspomnieć.  
Literatura: trochę więcej kontekstu o pracach.

Źródło slajdów: `report/prezentacje/spotkanie2/spotkanie2.tex`.

---

## 0. Tytuł

- Kim jesteście, przedmiot, że to **Etap 2 / Fundament**
- Jednym zdaniem: XAI lokalne na SST-2 + SNLI + artefakty hipotezy

## 1. Plan prezentacji

- Krótko przejść spis: lit → dane → TF-IDF → BiLSTM → porównanie → aplikacja → dalej
- Nie czytać listy na głos — „dziś domykamy fundament przed metodami XAI”

---

## Cel i pytania badawcze

### 2. Cel projektu

- Trzy cele: porównanie lokalnego XAI, wierność (comp/suff), artefakty NLI
- RQ1 / RQ2 / RQ3 — po jednym zdaniu każde (wierność × setup; poprawność implementacji; hipoteza vs przesłanka)
- Podkreślić: dziś **nie** pokazujemy jeszcze pełnego XAI, tylko fundament

### 3. Dzisiaj = Etap 2 (Fundament)

- Lewa kolumna: co już jest (dane, TF-IDF+hyp-only, BiLSTM scratch+SEP, analiza cech)
- Prawa: co świadomie później (DistilBERT EN, HerBERT PL, metody XAI)
- Most: „najpierw modele i decyzje, potem wyjaśnienia”

---

## Literatura → decyzje

> Tu mów więcej treści — to nie ma być lista hashtagów.

### 4. XAI: lokalne vs globalne — definicje

- **Globalne:** „jak model działa ogólnie na zbiorze?” — reguły / średnie wagi cech
  - przykład globalny: waga „wonderful” w LR na całym SST-2; reguła negacja→contradiction
- **Lokalne:** „dlaczego *ta* predykcja?” — ranking słów dla jednej próbki
  - przykład: „dull, predictable mess” → dull/mess ciągną negative
- Różnica: to samo słowo może być ważne globalnie, a w danym zdaniu nie (i odwrotnie)

### 5. Dlaczego wybraliśmy metody lokalne?

**Saleem et al. (2022) i podobne przeglądy globalne**
- Przegląd metod interpretacji sieci, z naciskiem na perspektywy *globalne* (co model robi „w całości”)
- U nas cel inny: wyjaśnić *pojedynczą* decyzję i zmierzyć, czy wyjaśnienie jest wierne

**Madsen / Atanasova (przeglądy / ramy porównania)**
- Pokazują, jak w ogóle porównywać metody XAI w NLP
- Ostrzegają: różne prace używają różnych metryk i protokołów → wyniki trudno zestawić
- Stąd u nas: jasne decyzje ewaluacji z góry (później delete+mask, baselines)

**Nasz wybór**
- IG, LIME, SHAP, attention rollout — bo da się je liczyć per przykład i mierzyć wierność (ERASER)

### 6. Jak oceniać wyjaśnienia — ERASER

**DeYoung et al. — ERASER (benchmark)**
- Benchmark do oceny wyjaśnień w NLP: nie tylko „czy wygląda sensownie”, tylko czy jest *wierne* modelowi
- *Faithfulness*: czy słowa wskazane przez metodę naprawdę wpływają na decyzję?

**Dwie metryki (wytłumacz intuicyjnie)**
- **Comprehensiveness:** wyrzuć „ważne” słowa → czy pewność klasy mocno spada? (duży spadek = dobre)
- **Sufficiency:** zostaw tylko „ważne” → czy model nadal trzyma etykietę? (mały spadek = dobre)
- Pełne liczby: Etap 3; dziś tylko definicja i po co to jest

### 7. ERASER — pułapki (dlaczego dwie strategie)

- Usuwanie słów → tekst OOD → spadek pewności może być artefaktem dziwnego inputu
- Jeśli i metoda, i ewaluacja maskują → LIME/SHAP mogą wypaść „za ładnie”
- Madsen: niespójna ewaluacja między papierami
- **Nasza odpowiedź:** delete *i* mask + punkty odniesienia (Etap 3):
  - **random** — losowe ważności słów (dolna granica: jeśli „prawdziwa” metoda nie bije losu, coś jest nie tak)
  - **occlusion** (leave-one-out) — wyłączamy po kolei słowo / fragment i patrzymy, jak zmienia się $P(\hat y)$; im większa zmiana, tym ważniejsze słowo
  - **grad×input** — szybkie przybliżenie: gradient wyjścia × wartość cechy (embeddingu); tanie, ale cierpi na nasycenie aktywacji (gradient ≈ 0 mimo ważnej cechy)

### 8. Artefakty hipotezy w NLI

**Gururangan et al. (2018) — „Annotation Artifacts…”**
- Pokazali, że na SNLI (i podobnych) wiele etykiet da się przewidzieć *z samej hipotezy*
- Hipotezy mają schematy adnotacji (np. negacje → contradiction; ogólniejsze słowa → entailment)
- Model może „nie czytać” relacji P–H, a i tak mieć przyzwoitą trafność

**Poliak et al. (2018) — hypothesis-only baselines**
- Systematycznie mierzą baseline „tylko hipoteza” na wielu zbiorach NLI
- Na SNLI hyp-only ~67–69% w literaturze (dużo powyżej 33% losowości)
- Wniosek: zbiór ma silne artefakty; trzeba o tym pamiętać przy interpretacji modeli

**U nas (RQ3)**
- Już: hyp-only TF-IDF
- Później:
  - **$M_H$ (mass / udział hipotezy):** z lokalnego wyjaśnienia (IG/LIME/…) sumujemy |ważności| tokenów hipotezy i dzielimy przez sumę |ważności| wszystkich tokenów treści (bez `[CLS]`/`[SEP]`/`[PAD]`). Wysokie $M_H$ = wyjaśnienie „patrzy” głównie na H.
  - **Test podmiany przesłanki (interwencja):** bierzemy przykłady, gdzie model ufa hipotezie; podmieniamy przesłankę na inną (niespójną z H) i sprawdzamy, czy predykcja się zmienia. Jeśli przy wysokim $M_H$ decyzja prawie nie drgnie → model faktycznie ignoruje P.
- Mów ostrożnie: „zależność od hipotezy”, nie „model oszukuje”

### 9. Attention is not Explanation (Jain & Wallace, 2019)

**O czym jest praca**
- Klasyczna teza: ludzie często biorą wagi attention za wyjaśnienie „które słowa zdecydowały”
- Autorzy sprawdzają, czy attention jest *wierne* (faithful), nie czy „ładnie wygląda”

**Co robili**
- Modele BiLSTM + attention, m.in. SST, IMDb, **SNLI**
- **Porównanie attention z gradientami i leave-one-out (korelacja rang)**
  - Dla każdego przykładu mają trzy rankingi słów: (1) wagi attention, (2) |gradient| wyjścia po wejściu, (3) leave-one-out = jak bardzo zmienia się predykcja po usunięciu słowa
  - Liczą **korelację rang** (Kendall τ): czy kolejność „ważności” według attention zgadza się z kolejnością według gradientów / LOO?
  - Jeśli τ jest niskie → attention wskazuje inne słowa niż metody oparte na wpływie na wyjście
- **Eksperymenty kontrfaktyczne**
  - **Permutacja wag:** mieszają wagi attention między tokenami (stany ukryte bez zmian) i patrzą, czy predykcja się sypie. Często prawie nie — więc „gdzie model patrzy” nie determinuje decyzji.
  - **Adversarial attention:** szukają rozkładu wag *jak najbardziej innego* od oryginału, ale takiego, że wyjście modelu prawie się nie zmienia. Jeśli da się to zrobić → oryginalne attention nie jest konieczne do decyzji.

**Główne wyniki**
- Słaba / umiarkowana korelacja attention z innymi miarami ważności
- Często można przestawić wagi i wyjście prawie się nie zmienia
- Da się znaleźć bardzo odległe rozkłady attention przy prawie niezmienionej decyzji

**Wniosek autorów**
- Standardowego attention **nie** należy traktować jako wyjaśnienia decyzji

**Most do nas**
- Dlatego attention (rollout) będzie u nas *punktem odniesienia*, nie złotym standardem

### 10. Attention is not *not* Explanation (Wiegreffe & Pinter, 2019)

**O czym jest praca**
- Bezpośrednia odpowiedź na Jain & Wallace
- Zgadzają się: korelacja attention z gradientami/LOO jest słaba — to ważny wynik
- **Krytyka kontrfaktów J&W:** u Jaina adversarial / permutacja *narzuca* nowe wagi attention „z ręki”, przy zamrożonych stanach ukrytych i parametrach. Ale w prawdziwym modelu attention **nie jest gałką**, którą kręcisz z zewnątrz — wychodzi z wyuczonego modułu razem z resztą sieci. Więc „da się znaleźć inne wagi przy tej samej predykcji” nie dowodzi, że oryginalne attention jest niewierne; to trochę jak podmienić wynik pośredni w sieci i udawać, że to nadal ten sam mechanizm.

**Argumenty**
- Odcięcie attention od parametrów przy adversarial search nie oddaje, jak attention naprawdę powstaje
- Istnienie alternatywnego wyjaśnienia ≠ oryginał jest fałszywy („jedno z wielu”)
- Rozróżnienie: wyjaśnienie *wiarygodne dla człowieka* vs *wierne modelowi*

**Ich testy (w skrócie)**
- Uniform attention (czy w ogóle potrzebne?)
- Stabilność między ziarnami
- Diagnostyczny MLP ważony narzuconym attention
- Adversarial, ale spójny z całym modelem

**Wniosek**
- Attention niesie pewien sygnał o relacji token–predykcja
- Ale **nie** wolno go traktować jako jedynej, wiernej interpretacji

**U nas**
- Rollout = tani baseline przy transformerze; spodziewamy się słabszej wierności niż IG/LIME/SHAP

### 11. Literatura → decyzje — dlaczego tak?

Przejść listę jako most (literatura → konkret u nas):
- Lokalne + ERASER → mierzymy na przykładach; comp/suff w Etapie 3
- Gururangan/Poliak → hyp-only obowiązkowy; RQ3 później
- Model liniowy → TF-IDF+LR jako GT atrybucji pod RQ2
- Jain/Wiegreffe → attention nie jest #1 metodą
- e-SNLI → dodatek: zgodność z highlights człowieka

### 12. Decyzje metodologiczne — co i dlaczego

Przy każdej decyzji: *co* + *po co* (nie tylko hasło)
- **Perturbacje P+H (RQ3 / $M_H$); ablacja sama H osobno**
  - Przy LIME/SHAP/wierności na NLI domyślnie ruszamy słowa w **obu** zdaniach (premisa + hipoteza). Inaczej nie da się policzyć, jaka część wyjaśnienia siedzi w H vs P ($M_H$).
  - **Ablacja „sama H”:** osobny wariant eksperymentu, gdzie perturbujemy tylko hipotezę — diagnostyka / porównanie, nie domyślny protokół.
- IG baseline `[PAD]` — standard Captum
- `delete` i `mask` — żeby nie faworyzować jednej rodziny metod
- **BiLSTM domyślnie; CNN awaryjnie przy problemach IG/cuDNN**
  - Integrated Gradients potrzebuje gradientów po embeddingach wzdłuż ścieżki.
  - Szybka implementacja LSTM w CUDA (**cuDNN**) bywa nieprzyjazna dla takich gradientów (trzeba wyłączać cuDNN / obchodzić dropout w trybie eval) — czasem to się psuje albo mocno spowalnia.
  - Plan B: zamiast BiLSTM wziąć **CNN** na embeddingach (łatwiejsze IG), jeśli LSTM zablokuje pracę.
- NLI teraz: jedna sekwencja + SEP; bi-encoder B i porównanie GloVe/fastText w kolejnym etapie

---

## Słowniczek (szybkie objasnienia)

| Hasło | Co to znaczy (1–2 zdania) |
| --- | --- |
| **random** | Losowe ważności słów — kontrola „dolnej granicy” wierności. |
| **occlusion** | Wyłącz słowo i zobacz zmianę predykcji; duża zmiana = ważne słowo. |
| **grad×input** | Gradient × wartość cechy; szybkie, ale może dawać 0 przy nasyceniu. |
| **$M_H$** | Udział |ważności| z hipotezy w całym wyjaśnieniu (P+H). |
| **Test podmiany P** | Zmień przesłankę; jeśli decyzja stoi przy wysokim $M_H$ → model ignoruje P. |
| **Korelacja rang (τ)** | Czy ranking ważności z attention = ranking z gradientów / LOO? |
| **Permutacja attention** | Przestaw wagi uwagi; jeśli predykcja stoi → attention nie determinuje decyzji. |
| **Adversarial attention** | Szukaj innych wag przy prawie tej samej predykcji. |
| **„Nie dokręcane z zewnątrz”** | Attention powstaje z wyuczonego modułu; nie wolno go traktować jak osobnej gałki. |
| **Perturbacje P+H** | Ruszamy oba zdania, żeby mierzyć $M_H$; sama H = ablacja. |
| **IG / cuDNN** | Gradienty IG na LSTM+cuDNN bywają problematyczne → awaryjnie CNN. |

---

## Dane

### 13. Zadania i zbiory — po co dwa?

- SST-2 = 1 zdanie, 2 klasy; SNLI = para, 3 klasy; e-SNLI = highlights
- Po co oba: XAI na różnych typach wejścia

### 14. SST-2 — przykłady

- Przeczytać krótko pos / neg z slajdu
- Uwaga: oficjalny test GLUE bez etykiet → u nas test = GLUE val (872)

### 15. SNLI — przykłady (ta sama premisa)

- Pokazać, że ta sama P + trzy H → trzy etykiety
- Wspomnieć e-SNLI highlights jako dodatek (porównanie z modelem później)

### 16. Podziały

- Liczby train/val/test; SNLI train = 50k subset
- Wykresy: klasy zrównoważone (SNLI), SST-2 lekko nierówno
- Następnie osobny slajd: „Podział danych: co sprawdziliśmy?”.
- Powiedzieć precyzyjnie: nie ma identycznych wejść między splitami (SST-2: tekst, SNLI: cała para). Grupujemy identyczne teksty przed podziałem, zachowując oryginalne etykiety.
- Wyjaśnić, że SST zawiera też fragmenty zdań. Grupowanie identycznych tekstów usuwa dokładne przecięcia, ale nie dowodzi rozłączności według zdań źródłowych. Nie mówić „wykluczyliśmy każdy rodzaj leakage”.

---

## TF-IDF + regresja logistyczna

### 17. TF-IDF + LR — przypomnienie

- TF-IDF: n-gramy, częstość × rzadkość
- LR: suma wkładów cech
- **Klucz:** $\mathrm{imp}=w\cdot x$ to algebra, nie heurystyka XAI → GT pod RQ2 (IG/LIME powinny to odtwarzać)

### 18. Wyniki TF-IDF + LR

- SST-2 ~0.82; SNLI para ~0.62; hyp-only ~0.63
- Wniosek: hyp-only ≈ para → artefakty już na fundamencie

### 19. Metryki baseline — test

- Pokazać wykres; porównać z losowością (SST-2 0.5, SNLI ~0.33)
- Hyp-only nie jest „słaby” — to diagnostyka

### 20. SNLI: para vs hyp-only

- Wykres val/test: różnica znikoma
- Most do analizy wag / RQ3

### 21. SST-2 — cechy per klasa

- Positive: good, powerful, fun, entertaining, best / negative: bad, too, lacks, no, worst
- Intuicyjne — model „uczy się sentymentu leksykalnego”
- To też pokazuje, jak wygląda GT atrybucji

### 22. SNLI hyp-only — artefakty leksykalne

- Entailment: person/people/outdoors; contradiction: no/nobody/cat; neutral: for/tall/sad
- Zgodne z literaturą (Gururangan/Poliak)
- Podkreślić: to nie głęboka sieć — wystarczy bag-of-words

### 23. SNLI para: skąd biorą się silne wagi?

- Top-50 |w| ≈ hipoteza; cały słownik bardziej zrównoważony
- Wagi cech H stanowią sygnał do analizy, ale nie dowodzą pomijania P w konkretnych decyzjach
- Most: dlatego XAI na NLI musi umieć przypisać tokeny do P vs H

---

## BiLSTM

### 24. Architektura BiLSTM

- Pipeline: emb → BiLSTM → masked mean → Linear
- Poziom średni między BoW a DistilBERT
- Po co dla XAI: nieliniowy, ale wciąż trenowalny lokalnie/Colab
- Wariant A: `premise <sep> hypothesis`; B później

### 25. Embeddingi i trening

- Scratch w obu językach; porównanie z GloVe EN i fastText EN/PL w kolejnym etapie
- Lekki grid na GPU; retrain do 12 epok / patience 3
- Podpisać tabelę: best z val (oba zadania emb200/h256/drop0.5, lr 0.001)

### 26. Wyniki BiLSTM (po tuningu)

- SST-2 test 0.806 / val 0.927; SNLI test 0.626 / val 0.637
- Wspomnieć overfitting na train SST-2 (widać na slupkach) — nie dramatyzować

---

## Porównanie i wnioski

### 27. TF-IDF vs BiLSTM

- Wykres val/test oba taski
- SST-2: wyższa walidacja, ale gorszy test BiLSTM; SNLI: mały wzrost wobec modelu pary, poniżej hyp-only

### 28. Δ accuracy na teście

- −1.61 pp SST-2; +0.55 pp SNLI (z pełnej precyzji metryk, jeden przebieg)
- SNLI przy scratch + 50k — sprawdzimy wyniki DistilBERT EN i HerBERT PL bez zakładania poprawy

### 29. Wnioski z etapu fundamentów

- Cztery punkty ze slajdu — spokojnie, bez powtarzania wszystkich liczb
- Domknięcie Etapu 2 = lit + dane + 2 rodziny modeli + wyjaśnienie liniowe

---

## Aplikacja

### 30a. Aplikacja: stan na Etap 2

- Od razu budujemy docelową aplikację (React + FastAPI), a nie jednorazowe demo
- Eksplorator: SST-2 „Not a bad film, but it never quite takes off.” → predykcja + podświetlenie słów z wag TF-IDF + LR
- BiLSTM: tylko predykcja; wyjaśnienia dla niego odblokują się w Etapie 3
- Artefakty SNLI: „Nobody is outside.” → sprawdzić bieżące predykcje pary, hyp-only i BiLSTM; zgodność oddzielnych modeli nie dowodzi ignorowania przesłanki
- Uruchomienie: `uv run uvicorn api.main:app --reload` oraz `npm run dev` w `web/`; fallback: zrzuty ze slajdu

### 30b. Aplikacja: mapa postępu

- Strona „Postęp”: odczytać aktualną liczbę odblokowanych funkcji z konfiguracji/API, oś etapów 1–5
- Pozostałe widoki (porównanie metod, wierność, e-SNLI, ablacje) już istnieją na danych przykładowych, rozmyte z nakładką „Dostępne w Etapie X”
- Na każdym kolejnym spotkaniu pokażemy, co się odblokowało

---

## Plan na kolejny etap

### 31. Po Spotkaniu 2 (= start Etapu 3)

- DistilBERT + predict_proba
- BiLSTM PL: import zakończony, analiza błędów i XAI; GloVe/fastText i bi-encoder B w obowiązkowym kolejnym etapie
- IG / LIME / SHAP / attention + pierwsze comp/suff
- W aplikacji: odblokowanie DistilBERT, metod XAI i porównania metod

### 32. Podsumowanie

- 3–4 bullet’y ze slajdu
- „Dziękujemy / pytania”
- Ewentualnie: gdzie leży kod / wyniki (jeśli ktoś zapyta)

---

## Szybkie przypomnienia czasowe

| Blok | Orientacyjnie |
| --- | --- |
| Cel + lit | ~6–8 min (lit najgęstsza) |
| Dane | ~2 min |
| TF-IDF + cechy | ~5–6 min |
| BiLSTM + porównanie | ~4 min |
| Aplikacja + plan | ~4–5 min |
| **Razem** | **~20–25 min** + Q&A |
