# [Poliak i in., 2018] Hypothesis Only Baselines in Natural Language Inference

**Link:** https://aclanthology.org/S18-2023 (PDF: https://aclanthology.org/S18-2023.pdf), *SEM 2018 (7th Joint Conference on Lexical and Computational Semantics), New Orleans, 5-6 czerwca 2018, s. 180-191 (dane konferencji z nagłówka PDF)  
**Data czytania:** 2026-10-10  
**Status:** przeczytany dokładnie (tekst główny, tabele 1-4, opisy rysunków i bibliografia). Tekst pobrałem jako wyciąg z PDF, więc rysunków nie widziałem: wykresy z Fig. 2 oceniam tylko po podpisie i opisie w tekście, a listy słów z Fig. 3 są czytelne w wyciągu. Kodu z repozytorium autorów nie sprawdzałem.  
**Grupa tematyczna:** dane (artefakty zbioru, SNLI) / tło do oceny wyjaśnień

---

## Problem i teza

Zbiory NLI zakładają, że etykieta (entailment / neutral / contradiction) wynika ze związku między przesłanką a hipotezą. Autorzy pytają, czy modele widzące **tylko hipotezę** potrafią przewidywać etykietę lepiej niż klasa większościowa. Jeśli tak, to w zbiorze są nieprzypadkowe regularności statystyczne, które pozwalają "rozwiązać" część zadania bez czytania przesłanki. Proponują więc baseline hypothesis-only jako obowiązkowy punkt odniesienia przy raportowaniu nowych zbiorów i modeli NLI, zamiast samej klasy większościowej. Zastrzegają, że nie definiują warunków wystarczających dla "rozumienia języka", tylko warunek konieczny: sensowne NLI powinno zależeć od obu zdań.

## Metoda

To nie jest metoda wyjaśniania, tylko diagnostyka zbioru danych.

- **Model:** zmodyfikowany InferSent (Conneau i in., 2017): BiLSTM, max-pooling po stanach ukrytych, MLP klasyfikujący. Zmiana polega na tym, że na wejściu jest wyłącznie hipoteza (Fig. 1b), bez przesłanki.
    
- **Wejście i trening:** tokenizacja NLTK, 300-wymiarowe GloVe (840 mld tokenów, Common Crawl), dla słów nieznanych wektor OOV z GloVe. SGD, początkowy learning rate 0,1, zanik 0,99, maksymalnie 20 epok. Wczesne zatrzymanie: gdy dokładność na dev spada, learning rate dzielony przez 5, koniec treningu przy learning rate < 10^-5.
    
- **Analiza słów "give-away" (sekcja 6.1):** dla każdego słowa $w$ i etykiety $l$ liczą
    
    $$p(l \mid w) = \frac{\text{count}(w, l)}{\text{count}(w)}$$
    
    Jeśli rozkład jest silnie skośny, słowo może zdradzać etykietę. Krzywe (Fig. 2) pokazują, ile zdań zawiera przynajmniej jedno słowo z $p(l \mid w) \geq x$ dla pewnej etykiety, przy zmiennym progu $x$.
    
- **Analiza gramatyczności (6.3):** ręczne oznaczenie 200 zdań z FN+ (po 50 w czterech grupach: etykieta prawdziwa x predykcja modelu).
    
- **Analiza semantyki leksykalnej (6.4):** rozbicie wyników na 16 własności proto-ról w SPR (Tabela 4).
    

## Dane i konfiguracja eksperymentów

- **Dziesięć zbiorów NLI**, pogrupowanych według sposobu powstania:
    - _elicited_ (hipotezy pisane przez ludzi): SNLI (ok. 550 tys.), MultiNLI (ok. 425 tys.),
    - _judged_ (pary tworzone automatycznie, etykiety od ludzi): SICK, Add-one RTE (ADD-1), SciTail, MPE, JOCI,
    - _recast_ (przekształcone z innych zadań, minimalna ingerencja człowieka): SPR, DPR, FN+ (za White i in., 2017).
- **Etykiety:** 2 klasy (DPR, SPR, FN+, ADD-1, SciTail) lub 3 klasy (SNLI, MNLI, SICK, MPE, JOCI). JOCI, oryginalnie porządkowe 1-5, sprowadzono do 3 klas (1 = contradiction, 2-4 = neutral, 5 = entailment) i podzielono losowo 80:10:10, bo nie ma standardowego podziału.
- **Podziały:** standardowe train / dev / test. Dla MultiNLI raportowane tylko dev (etykiety testowe dostępne na Kaggle).
- **Metryka:** accuracy, porównanie z klasą większościową (MAJ), różnica bezwzględna i procentowa.

## Wyniki i wnioski

- **Sześć z dziesięciu zbiorów:** hypothesis-only istotnie przewyższa klasę większościową. Cztery zbiory (DPR, ADD-1, SICK, MPE) dają wynik równy majority, bo model sprowadza się do zawsze tej samej etykiety.
- **SNLI (Tabela 2):** test 69,00% vs 34,28% dla majority (+34,72 pkt, ponad dwukrotnie). Dla porównania baseline z oryginalnej pracy to 78,2%, a SOTA wówczas 89,3%. Czyli sama hipoteza daje ponad 2/3 dokładności, a pełne SOTA tylko ok. 20 pkt więcej.
- **MultiNLI (dev):** ok. 55,5% (matched) i 55,2% (mismatched) vs ok. 35% majority. Wynik niższy niż na SNLI, co autorzy czytają jako wskazówkę, że wiele gatunków może zmniejszać stronniczość, ale jej nie usuwa.
- **SPR:** hypothesis-only (86,57% test) przewyższa najlepszy wówczas raportowany wynik (80,6%). Największe zyski dla własności typu aware (+48%), used in, volitional, sentient, bo da się je zgadnąć z leksykalnej semantyki argumentu (np. "Experts were sentient" prawda, "The campaign was sentient" fałsz).
- **FN+:** model poprawia się niemal wyłącznie na klasie not-entailed (76,31% vs 56,79%, +34,37%), a na entailed jest na poziomie majority (44,18% vs 43,20%). Ręczna analiza 200 zdań sugeruje, że wykorzystywana jest gramatyczność: spośród 50 poprawnie sklasyfikowanych entailed 88% gramatycznych, spośród 50 błędnie oznaczonych jako entailed tylko 38%. Dla not-entailed odpowiednio 20% (poprawnie) i 68% (błędnie).
- **Słowa "give-away" w SNLI (Fig. 3, wyłącznie słowa o częstości >= 5):** dla contradiction m.in. sleeping (0,88, 108 wystąpień), Nobody (1,00, 52), alone, no, empty; dla neutral m.in. tall, competition, because, birthday; dla entailment m.in. instrument, touching, ogólniki typu activity, transportation. W MPE rozkłady są bliskie jednostajnym (głównie 0,5-0,67), co zgadza się z brakiem przewagi nad majority.
- **Interpretacja autorów:** crowdworkerzy piszący sprzeczne hipotezy sięgają po proste strategie (zaprzeczenie czynności przez "śpi", uniwersalna negacja), bo protokół tego nie ogranicza. Nie unieważnia to zbiorów, ale hypothesis-only należy raportować jako mocniejszy baseline.
- **Różnicy zależnej od protokołu tworzenia zbioru nie widać:** autorzy wprost piszą, że nie ma jednoznacznych trendów według kategorii elicited / judged / recast.

## Ograniczenia

- **Jedna architektura i brak informacji o powtórzeniach:** wszystkie wyniki pochodzą z jednego zmodyfikowanego InferSent. Brak informacji o wielu ziarnach i o testach istotności, mimo że w tekście pada "significantly". Nie wiem więc, jak stabilne są małe różnice (np. FN+ test +3,63 pkt).
- **Korelacja, nie dowód użycia:** $p(l \mid w)$ pokazuje związek słowa z etykietą, ale praca nie robi ablacji (usunięcia słów i pomiaru spadku dokładności), więc nie wykazuje, że model faktycznie z tych słów korzysta. Przy niskich częstościach wartość 1,00 jest łatwa do uzyskania (np. opposing, 5 wystąpień), a autorzy tylko filtrują słowa o częstości < 5, bez wygładzania.
- **Analiza gramatyczności:** ręczna, na 200 zdaniach, bez podanej zgodności oceniających. To wskazówka, nie pomiar.
- **Nie odróżnia artefaktów od wiedzy o świecie:** autorzy przyznają przy SPR, że część zysku to uprawniona wiedza leksykalna, więc nie każdy wynik powyżej majority oznacza wadę zbioru. W DPR hipoteza semantycznie zawiera przesłankę, a model mimo to nie wychodzi poza majority.
- **Dziwne liczby w Tabeli 2 (do sprawdzenia w kodzie lub PDF):** dla SciTail hypothesis-only ma identyczną wartość na dev i test (66,56), a majority różni się mocno (50,38 vs 60,04). Może to być pomyłka w tabeli. Podpis Fig. 2 mówi o liczbie zdań, a opis w tekście o "proporcji".
- **Kontekst czasowy:** praca z 2018, BiLSTM + GloVe. Nie sprawdza modeli pretrenowanych (BERT i podobnych), więc dla nich nic nie wynika wprost.
- **Prace równoległe:** Gururangan i in. 2018 (Annotation artifacts in NLI data) oraz Tsuchiya 2018 pokazali podobne wyniki na części tych zbiorów (autorzy wspominają trzy z dziesięciu). Krytyki tej pracy nie szukałem.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Tło i uzasadnienie ostrożności przy NLI:** praca dokumentuje, że na SNLI sama hipoteza daje ok. 69% accuracy. Dla naszego zadania NLI oznacza to, że wyjaśnienie wiernie opisujące model może mocno podkreślać słowa z hipotezy (typu "no", "nobody", "sleeping"), bo model faktycznie na nich polega. Nie byłby to błąd metody wyjaśniania, tylko wierne odzwierciedlenie skrótu, który model znalazł. Pasuje to do rozróżnienia _faithful_ vs _plausible_ z notatek o Wiegreffe i Pinter oraz Bastings i Filippova: wyjaśnienie wierne może nie wyglądać sensownie.
- **To samo zjawisko co w notatce o Mersha i in.:** tam "rutgers" i nagłówki w 20 Newsgroups, tu słowa-skróty w SNLI. Razem dają spójny argument, że same podświetlenia słów nie wystarczą do oceny modelu bez metryk wierności i znajomości zbioru.
- **Ryzyko dla metryk ERASER na NLI (hipoteza do sprawdzenia):** jeśli hipoteza niesie dużo sygnału, usuwanie jej słów (comprehensiveness) może zmieniać predykcję silniej niż usuwanie słów przesłanki. Przy interpretacji krzywych dla SNLI warto rozdzielić wkład tokenów z hipotezy i z przesłanki, zamiast patrzeć tylko na wspólny ranking. Praca tego nie bada, to mój wniosek z porównania.
- **Opcjonalny pomysł (do rozważenia, nie decyzja):**
    - tani test diagnostyczny dla naszego modelu NLI: accuracy na samej hipotezie (np. przez zastąpienie przesłanki pustym tekstem lub osobne dostrojenie), do zestawienia z pełnym wynikiem,
    - statystyka opisowa: jaka część masy atrybucji (IG, SHAP, LIME) przypada na tokeny hipotezy, a jaka na przesłankę. Nie wiem, czy mieści się to w zakresie projektu, dlatego zostawiam jako pomysł.
- **Powiązanie z notatką o Jain i Wallace:** tam dla SNLI attention liczono nad przesłanką z hipotezą jako zapytaniem. Skoro hipoteza sama niesie sporo informacji, ciekawe jest, jak duża część wyniku tego modelu wynika z hipotezy. Praca Jain i Wallace tego nie rozstrzyga, to otwarte pytanie.
- **Czego nie przenosimy:** wyniki dotyczą BiLSTM z GloVe, nie DistilBERT. To, że dostrojony transformer też korzysta z takich skrótów, jest hipotezą (do sprawdzenia w Gururangan i in. 2018 oraz empirycznie), a nie wynikiem tej pracy.
- Metody, zbioru ani modelu stąd nie bierzemy. SNLI mamy już w planie.

## Cytaty (krótkie, ze stronami)

- "ignoring the provided context is a degenerate solution" (abstrakt, s. 180)
- "interesting natural language inference should depend on both premise and hypothesis" (s. 180)

## Pytania i wątpliwości

- Czy dostrojony DistilBERT na SNLI ma podobny poziom hypothesis-only i czy te same słowa ("no", "nobody", "sleeping") dostają wysoką atrybucję w IG / SHAP / LIME? Do sprawdzenia w Etapie 2 na własnych danych.
- Jak rozdzielić wkład hipotezy i przesłanki w naszym wspólnym interfejsie (`predict_proba` + agregacja do poziomu słów), skoro DistilBERT dostaje jedną sklejoną sekwencję?
- Czy usuwanie słów hipotezy w ERASER daje inne wzorce niż usuwanie słów przesłanki? Do opisania w sekcji ograniczeń metryk.
- Czy wartości SciTail w Tabeli 2 (identyczne dev i test) są poprawne? Zweryfikować w PDF lub repozytorium autorów (https://github.com/azpoliak/hypothesis-only-NLI).
- Do przeczytania: Gururangan i in. 2018 (Annotation artifacts in NLI data), Tsuchiya 2018, McCoy i in. (heurystyki w NLI, z pamięci, do zweryfikowania), Rudinger i in. 2017 (stronniczość w SNLI).