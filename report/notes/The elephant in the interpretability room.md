# [Bastings i Filippova, 2020] The elephant in the interpretability room: Why use attention as explanation when we have saliency methods?

**Link:** https://arxiv.org/abs/2010.05607 (PDF: https://arxiv.org/pdf/2010.05607), BlackboxNLP 2020 (informacja z pamięci, w pobranym tekście brak danych o konferencji, do potwierdzenia)  
**Data czytania:** 2026-10-09  
**Status:** przeczytany dokładnie (cały tekst główny oraz bibliografia). Rysunek 1 (typowy model w debacie) jest tylko ilustracją, nie wpływa na treść.  
**Grupa tematyczna:** attention / ocena wyjaśnień (stanowisko, _position paper_)

---

## Problem i teza

Praca stanowiskowa, bez własnych eksperymentów. Autorzy przeglądają debatę „czy attention to wyjaśnienie?" (Jain i Wallace, Serrano i Smith, Wiegreffe i Pinter, Pruthi i in.) i zauważają, że w tych pracach domyślnym **celem** wyjaśnienia jest wskazanie, które tokeny wejściowe są najważniejsze dla predykcji (i wiernie streszczają rozumowanie modelu), a domyślnym **użytkownikiem** jest twórca modelu, dla którego liczy się wierność, a nie wiarygodność dla człowieka. Dla takiego celu i użytkownika, twierdzą, metody saliency (gradienty, IG, LRP, occlusion) są lepiej dopasowane, a nie ma „przekonujących powodów", żeby używać attention, poza tym, że przypadkiem daje jedną wagę na token. Postulują też, żeby autorzy jawnie podawali cel i użytkownika swoich wyjaśnień. Zastrzegają, że badanie _roli_ attention nadal ma sens (np. analiza głowic) i że przy innym celu lub użytkowniku attention może być użyteczne.

## Metoda

Przegląd i argumentacja, bez eksperymentów.

- **Opis debaty (sekcja 2):** toczy się głównie na prostych klasyfikatorach BiLSTM z jednym modułem attention (nie na transformerach). Wątki: czy badane zadanie jest właściwe (za Vashishth i in. 2019: w klasyfikacji pojedynczego tekstu attention jest mniej istotne niż w zadaniach z dwiema sekwencjami, jak NLI czy MT, bo uniform attention psuje NMT, a losowe prawie nie psuje klasyfikacji), czy zakłada się definicję przyczynową (Grimsley i in. 2020: bez możliwości „chirurgicznej interwencji" na attention nie jest ono wyjaśnieniem), czy attention można poprawić (Mohankumar i in., Tutek i Šnajder, Deng i in.).
- **Przegląd saliency (sekcja 3):**
    - _gradient_: norma L2 gradientu wyjścia klasy c po embeddingu słowa (czułość),
    - _gradient × input_ oraz _Integrated Gradients_ (iloczyn skalarny uśrednionego gradientu z (x_i − b_i), baseline np. zera lub powtórzone [MASK]), co daje jeden skalar ze znakiem na token,
    - _LRP_ (własne reguły propagacji dla warstw, w tym LSTM),
    - _occlusion_ f_c(x) − f_c(x z wyzerowanym x_i) lub „omission" (pominięcie słowa), wymaga n+1 przebiegów w przód i służy też do oceny innych metod (m.in. ERASER, DeYoung i in.).
    - Metod z modelem zastępczym (np. LIME) świadomie nie omawiają, bo są droższe.
- **Rozróżnienie _sensitivity_ vs _saliency_** (za Ancona i in. 2019): gradient mierzy czułość modelu na zmianę wejścia, a gradient×input i IG mierzą krańcowy wpływ słowa na predykcję. Model może być czuły na dane słowo, a mimo to nie było ono ważne dla predykcji.
- **Argumenty przeciw attention (sekcja 4):** (1) saliency uwzględnia całą ścieżkę obliczeń od embeddingów do wyjścia, attention tylko jeden punkt, a reprezentacje, nad którymi liczone jest attention, mogą już mieszać informację z innych tokenów, (2) ocenianie attention przez porównanie z miarami gradientowymi nasuwa pytanie, czemu nie użyć od razu tych miar, (3) łatwość implementacji nie jest argumentem (gradient po embeddingach to jedna linia w frameworku), (4) wydajność też nie (przebieg w przód i w tył jest tani).

## Dane i konfiguracja eksperymentów

Nie dotyczy (praca stanowiskowa). Wszystkie twierdzenia o wynikach pochodzą z cytowanych prac (np. Ding i in. 2019: saliency daje lepsze wyrównania słów w MT niż attention; Pruthi i in. 2020: attention można wytrenować tak, żeby nie wskazywało tokenów, na których model faktycznie polega). Nie sprawdzałem tych oryginałów, więc przytaczam je za autorami.

## Wyniki i wnioski

Wnioski stanowiskowe, nie empiryczne:

- Skoro celem jest wskazanie ważnych tokenów, a użytkownik jest twórcą modelu, attention nie ma przewagi nad metodami saliency, a ma wady (brak uwzględnienia mieszania informacji).
- Badanie roli attention (np. specjalizacja głowic u Voita i in. 2019, Michel i in. 2019) pozostaje uzasadnione, a przy innym celu i użytkowniku (Strout i in. 2019: nadzorowane attention pomaga ludziom szybciej wykonać zadanie) attention może być użyteczne.
- **Saliency to nie ostateczna odpowiedź (sekcja 6):** (i) zmiany prawdopodobieństwa przy usuwaniu słów mogą wynikać z tego, że wejście wypada poza rozkład treningowy (Hooker i in. 2019), a nie z braku ważnej cechy, dotyczy to occlusion i oceny przez usuwanie, (ii) część metod saliency bywa niewiarygodna (Kindermans i in. 2017) lub łamie aksjomaty (Sundararajan i in. 2017), (iii) wektor ważności per token jest „wyjaśnieniem" tylko w wąskim sensie, a interakcje między cechami wymagają np. rozszerzenia IG (Janizek i in. 2020), (iv) inne cele wymagają innych narzędzi (analiza kontrfaktyczna i wizualizacje, w tym Abnar i Zuidema 2020, DiffMask, modele z racjonalizacją).

## Ograniczenia

- **Brak własnych danych:** to argumentacja. Teza „saliency lepsze niż attention" nie jest tu testowana, tylko uzasadniana koncepcyjnie, a opiera się na dwóch przesłankach (cel = ważność tokenów, użytkownik = twórca modelu), które autorzy sami wyprowadzają z lektury i które nie zawsze zachodzą (przyznają, że użytkownik zwykle nie jest wprost podany).
- **Zakres:** debata dotyczy BiLSTM, a transformery (wiele głowic i warstw) są wspomniane tylko w tle. Argument o mieszaniu informacji jest tam jeszcze ważniejszy, ale też powstają metody typu rollout, które próbują to uwzględnić (Abnar i Zuidema są w pracy cytowani tylko jako narzędzie wizualizacji i analizy kontrfaktycznej, bez oceny).
- **Nie rekomendują konkretnej metody saliency** ani nie porównują ich ze sobą (odsyłają do Poerner i in. 2018 oraz Arras i in. 2019).
- **Pominięty LIME** (jako droższy surogat). Dla nas to luka, bo LIME i SHAP są w planie.
- Sami zaznaczają ograniczenia saliency (OOD przy usuwaniu, niewiarygodność niektórych metod, wąska ekspresyjność), co osłabia hasło „saliency jest odpowiedzią".

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Uzasadnienie struktury projektu:** nasz plan (IG, LIME, SHAP jako główne metody, attention rollout jako dodatkowa tylko dla transformera, ocena wierności przez ERASER) jest zgodny z duchem tej pracy: attention nie traktujemy jako gotowego wyjaśnienia, tylko jako jedną z ocenianych metod. Nie wynika z tego, że rollout wypadnie gorzej. To nadal hipoteza do sprawdzenia na naszych krzywych, a sama praca nie jest dowodem.
- **Cel i użytkownik (do sekcji „cel i zakres" w dokumentacji):** praca postuluje, żeby wprost napisać, komu i do czego służy wyjaśnienie. U nas to w pierwszej kolejności badacz/twórca modelu (wierność), a demo z podświetleniami obok siebie może mieć też drugi cel (czytelność dla człowieka). Warto to zapisać, zamiast zostawiać implicite. Powiązanie z rozróżnieniem _faithful_ vs _plausible_ z notatki o Wiegreffe i Pinter (zgodność z e-SNLI jako miara wiarygodności).
- **Rollout a argument o mieszaniu informacji:** zarzut, że attention w jednym punkcie nie uwzględnia mieszania informacji z innych tokenów, jest dokładnie tym, co rollout próbuje częściowo naprawić (mnożenie macierzy warstw z residualem, zob. notatka Abnar i Zuidema). Wiemy z tamtej notatki, że upraszcza to normy wektorów wartości, LayerNorm i FFN, więc nadal nie obejmuje całej ścieżki. To akapit do dyskusji i hipoteza do porównania z IG.
- **Decyzje metodologiczne do zapisania (źródło opisu, nie rozstrzygnięcie):**
    - agregacja IG do słowa: tu IG to iloczyn skalarny uśrednionego gradientu z (x_i − b_i), czyli suma po wymiarach embeddingu ze znakiem, a norma L2 jest użyta dla czystego gradientu (czułość). To różnica semantyczna (saliency vs sensitivity), którą warto uwzględnić przy wyborze agregacji w Captum,
    - **baseline dla IG:** autorzy wymieniają zera lub powtórzone [MASK]. W naszym planie baseline nie jest jeszcze ustalony, a dla DistilBERT trzeba wybrać (np. [PAD]/[MASK]), zapisać i najlepiej sprawdzić wrażliwość wyniku.
- **Ryzyko metryk:** zastrzeżenie o OOD przy usuwaniu słów (Hooker i in. 2019) pojawia się też w notatkach o Samek i in. (brak inpaintingu dla tekstu) i Ribeiro i in. (nienaturalne teksty). To trzeci niezależny głos, więc sekcja ograniczeń metryk ERASER powinna to jasno opisać. Samego rozwiązania stąd nie bierzemy (Hooker i in. 2019 do przeczytania).
- **Zadanie NLI a rola attention:** za Vashishth i in. (przez tę pracę, nie z oryginału) attention bywa ważniejsze dla zadań z dwiema sekwencjami niż dla klasyfikacji pojedynczego tekstu. To ciekawa hipoteza do porównania rollout na SST-2 i SNLI, ale tylko hipoteza.
- **Ewentualny dopisek do akapitu syntezy** (grupa „attention", po Abnar i Zuidema, Jain i Wallace, Wiegreffe i Pinter): [Bastings i Filippova, 2020] zauważają, że spór dotyczy implicite celu „które tokeny są najważniejsze" i użytkownika „twórca modelu", a dla tego celu lepiej sięgnąć po metody saliency niż po attention. Zmienia to pytanie z „czy attention jest wyjaśnieniem?" na „jak attention wypada na tle metod saliency przy tym samym celu", czyli dokładnie na to, co oceniamy w projekcie.

## Cytaty (krótkie, ze stronami)

- "there are no compelling reasons to use attention" (abstrakt; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Czy dla DistilBERT i naszych zadań rollout rzeczywiście przegrywa z IG/SHAP w metrykach wierności? Teza pracy jest argumentem, nie wynikiem.
- Jaki baseline dla IG w DistilBERT i jak zmiana baseline'u wpływa na wierność? Do sprawdzenia w Etapie 2 i zapisania.
- Jak w dokumentacji sformułować cel i użytkownika wyjaśnień (twórca modelu vs użytkownik końcowy), skoro demo ma też pokazywać podświetlenia „dla człowieka"?
- Do przeczytania: Serrano i Smith 2019, Hooker i in. 2019 (ocena przez usuwanie i OOD), Jacovi i Goldberg 2020 (definicja i ocena wierności), Arras i in. 2019 i Poerner i in. 2018 (porównania metod dla RNN). Do rozważenia: Vashishth i in. 2019 (attention w różnych zadaniach).
- Zweryfikować: dane konferencji (BlackboxNLP 2020), numer strony cytatu.