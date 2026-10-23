# Audyt dowodów cytowań

## Zakres aktualizacji PL — 19.10.2026

Dodano klucze `rybak2020klej`, `kocon2019polemo`, `wroblewska2017cdsc`, `mroczkowski2021herbert`. Poniższe podsumowanie liczbowe pozostaje historycznym audytem z 11.10, nie obejmuje nowych akapitów PL.

Metadane i podstawowy zakres publikacji sprawdzono w ACL Anthology. Kierunek CDSC ma dodatkowe potwierdzenie w pełnym tekście na s. 788 oraz w lokalnym audycie treningowych par (`docs/CDSC-E - audyt kierunku.md`). Twierdzenia o bieżących splitach i wynikach pochodzą z przypiętych danych oraz zapisanych runów, nie są przypisywane autorom artykułów. Nowe notatki znajdują się w `report/notes/`. Nie wykonano dla nowych akapitów całego wcześniejszego procesu mechanicznego sprawdzania cytatów; status tego rozszerzenia to bibliograficzna weryfikacja zakresu źródeł, nie pełny audyt dowodowy.

- **Projekt:** report
- **Data audytu:** 2026-10-11
- **Przejrzane pliki manuskryptu:** `main.tex`, `sections/wstep.tex`, `sections/stan_wiedzy.tex`, `sections/cel_zakres.tex`, `sections/metodologia.tex`, `sections/wyniki.tex`, `sections/dyskusja.tex`, `sections/wnioski.tex`
- **Pliki bibliografii:** `literatura.bib`
- **Metoda:** Cytowania sparsowane przez extract_citations.py; źródła pobrane jako PDF-y open access albo dostarczone przez użytkownika; tekst stron wyodrębniony PyMuPDF; ocena semantyczna wykonana przez agenta; każdy cytat dowodowy sprawdzony mechanicznie względem tekstu strony przez verify_quotes.py.
- **Wersja narzędzia:** 0.2.0

## Podsumowanie

| Status | Liczba |
|---|---:|
| SUPPORTED | 86 |
| PARTIALLY SUPPORTED | 1 |
| CONTRADICTED | 0 |
| NOT FOUND | 0 |
| NOT FULL-TEXT VERIFIED | 0 |
| SOURCE UNAVAILABLE | 4 |
| MANUAL REVIEW | 0 |
| **Razem** | **91** |

Kontrola cytatów: zweryfikowano 87, obniżono do MANUAL REVIEW 0.

## Sprawy nierozstrzygnięte i do ręcznej weryfikacji

| ID | Miejsce w manuskrypcie | Klucz cytowania | Status | Powód |
|---|---|---|---|---|
| F001b | `sections/stan_wiedzy.tex`:11 | saleem2022 | SOURCE UNAVAILABLE | Brak pliku PDF artykułu (ScienceDirect zwrócił kod 403 Forbidden). Wymagane ręczne dostarczenie pliku saleem2022.pdf... |
| F002 | `sections/stan_wiedzy.tex`:11 | saleem2022 | SOURCE UNAVAILABLE | Brak pliku PDF źródła (błąd pobierania 403 z repozytorium wydawcy). |
| F003 | `sections/stan_wiedzy.tex`:11 | saleem2022 | SOURCE UNAVAILABLE | Brak pliku PDF źródła (błąd pobierania 403). Notatki w projekcie potwierdzają to stwierdzenie, lecz audyt formalny wy... |
| F016 | `sections/stan_wiedzy.tex`:30 | shapdocs | SOURCE UNAVAILABLE | Dokumentacja online biblioteki (URL https://shap.readthedocs.io), brak pliku PDF w repozytorium. |

## Ustalenia

### F080a [SUPPORTED] (H1) Wyniki IG zależą wyraźnie od baseline'u (Enguehard 2023).

- **Miejsce w manuskrypcie:** `sections/cel_zakres.tex`, linia 16
- **Teza:** (H1) Wyniki IG zależą wyraźnie od baseline'u (Enguehard 2023).
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `enguehard2023`
- **Źródło:** Sequential Integrated Gradients: a simple but effective method for explaining language models; DOI 10.18653/v1/2023.findings-acl.477; https://aclanthology.org/2023.findings-acl.477.pdf; enguehard2023__0289d9b17a.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 8, strona drukowana 7562, sekcja: B Additional results using the "pad" token
- **Cytat dowodowy:**

  > When using the "pad" token as a baseline, SIG seems to perform similarly compared with using the "mask" one, while other methods perform significantly worse.

- **Kontrola cytatu:** match (strona PDF 8)
- **Ocena:** Potwierdzone: zmiana baseline'u z [MASK] na [PAD] radykalnie zmienia wyniki IG.
- **Sugerowane działanie:** Pozostawić.

### F080b [SUPPORTED] (H1) Wyniki metod gradientowych zależą od agregacji po wymiarze embeddingu (A...

- **Miejsce w manuskrypcie:** `sections/cel_zakres.tex`, linia 16
- **Teza:** (H1) Wyniki metod gradientowych zależą od agregacji po wymiarze embeddingu (Atanasova et al. 2020).
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `atanasova2020`
- **Źródło:** A Diagnostic Study of Explainability Techniques for Text Classification; DOI 10.18653/v1/2020.emnlp-main.263; https://www.aclweb.org/anthology/2020.emnlp-main.263.pdf; atanasova2020__9c9e38ab89.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 7, strona drukowana 3262, sekcja: 5 Results
- **Cytat dowodowy:**

  > Note that, InputXGradμ and GuidedBPμ, which are computed with a mean aggregation of the scores, have some of the worst results [...] In contrast, the L2 norm aggregation amplifies

- **Kontrola cytatu:** match (strona PDF 7)
- **Ocena:** Potwierdzone: agregacja L2 vs średnia diametralnie zmienia rankingi.
- **Sugerowane działanie:** Pozostawić.

### F080c [SUPPORTED] (H1) Wyniki salience zależą od konfiguracji i baseline'u (Bastings et al. 2022).

- **Miejsce w manuskrypcie:** `sections/cel_zakres.tex`, linia 16
- **Teza:** (H1) Wyniki salience zależą od konfiguracji i baseline'u (Bastings et al. 2022).
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `bastings2022`
- **Źródło:** ``Will You Find These Shortcuts?'' A Protocol for Evaluating the Faithfulness of Input Salience Methods for Text Classification; https://arxiv.org/pdf/2111.07367.pdf; bastings2022__ac8902bfb4.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: Abstract
- **Cytat dowodowy:**

  > We demonstrate that some of the most popular method configurations provide poor results even for simple shortcuts

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: konfiguracja metody salience ma kluczowy wpływ na skuteczność wykrywania skrótów.
- **Sugerowane działanie:** Pozostawić.

### F081 [SUPPORTED] (H2) Na DistilBERT rollout jest słabo zgodny z IG i niewiele lepszy od surowe...

- **Miejsce w manuskrypcie:** `sections/cel_zakres.tex`, linia 17
- **Teza:** (H2) Na DistilBERT rollout jest słabo zgodny z IG i niewiele lepszy od surowego attention.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `abnar2020`
- **Źródło:** Quantifying Attention Flow in Transformers; DOI 10.18653/v1/2020.acl-main.385; https://www.aclweb.org/anthology/2020.acl-main.385.pdf; abnar2020__33105b8823.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 5, strona drukowana 4194, sekcja: 4 Application of Attention Flow and Rollout
- **Cytat dowodowy:**

  > Even though for this model, all three methods have very low correlation with the input gradients, we can still see that attention rollout and attention flow are slightly better than raw attention.

- **Kontrola cytatu:** match (strona PDF 5)
- **Ocena:** Dosłowne potwierdzenie obserwacji autorów dla DistilBERT na SST-2.
- **Sugerowane działanie:** Pozostawić.

### F082a [SUPPORTED] (H3) Rankingi metod z metryk usuwania zmieniają się przy zmianie strategii us...

- **Miejsce w manuskrypcie:** `sections/cel_zakres.tex`, linia 18
- **Teza:** (H3) Rankingi metod z metryk usuwania zmieniają się przy zmianie strategii usuwania (Hooker et al. 2019).
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `hooker2019`
- **Źródło:** A Benchmark for Interpretability Methods in Deep Neural Networks; https://arxiv.org/pdf/1806.10758; hooker2019__c045135049.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > of the features are removed come from a different distribution (as can be seen in Fig. 1). Therefore, this approach clearly violates one of the key assumptions in machine learning: the training and ev

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: wpływ strategii usuwania i retrenowania na ocenę metod atrybucji.
- **Sugerowane działanie:** Pozostawić.

### F082b [SUPPORTED] (H3) Perturbacje usuwania cech tworzą sztuczne rozkłady podatne na zniekształ...

- **Miejsce w manuskrypcie:** `sections/cel_zakres.tex`, linia 18
- **Teza:** (H3) Perturbacje usuwania cech tworzą sztuczne rozkłady podatne na zniekształcenia (Slack et al. 2020).
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `slack2020`
- **Źródło:** Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation Methods; DOI 10.1145/3375627.3375830; https://arxiv.org/pdf/1911.02508; slack2020__3565c5c149.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 180, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > we demonstrate that post hoc explanations techniques that rely on input perturbations, such as LIME and SHAP, are not reliable.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: metody oparte na perturbacji wejścia generują punkty poza rozkładem rzeczywistym.
- **Sugerowane działanie:** Pozostawić.

### F083a [SUPPORTED] (H4) W NLI udział hipotezy w wyjaśnieniach jest powiązany z klasyfikacją na s...

- **Miejsce w manuskrypcie:** `sections/cel_zakres.tex`, linia 19
- **Teza:** (H4) W NLI udział hipotezy w wyjaśnieniach jest powiązany z klasyfikacją na samej hipotezie (Poliak et al. 2018).
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `poliak2018`
- **Źródło:** Hypothesis Only Baselines in Natural Language Inference; DOI 10.18653/v1/s18-2023; https://www.aclweb.org/anthology/S18-2023.pdf; poliak2018__b9cca75d0d.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 180, sekcja: Abstract
- **Cytat dowodowy:**

  > ther words, a baseline system with access only to hypotheses (Figure 1b) can be said to perform NLI only in the sense that it is un- derstanding language based on prior background knowledge. If this b

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: analiza modeli klasyfikujących pary na podstawie samej hipotezy.
- **Sugerowane działanie:** Pozostawić.

### F083b [SUPPORTED] (H4) W NLI udział hipotezy w wyjaśnieniach jest powiązany z podatnością model...

- **Miejsce w manuskrypcie:** `sections/cel_zakres.tex`, linia 19
- **Teza:** (H4) W NLI udział hipotezy w wyjaśnieniach jest powiązany z podatnością modelu na artefakty (Belinkov et al. 2019).
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `belinkov2019`
- **Źródło:** On Adversarial Removal of Hypothesis-only Bias in Natural Language Inference; DOI 10.18653/v1/s19-1028; https://www.aclweb.org/anthology/S19-1028.pdf; belinkov2019__35c800ff19.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 5, strona drukowana 260, sekcja: 4 Experiments and Results
- **Cytat dowodowy:**

  > Word Count ˆp(l|w) Baseline AdvCls (1,1) AdvDat (0.4,1) AdvDat (1,1) sleeping 108 0.88 0.24 15.63 53.13 -81.25

- **Kontrola cytatu:** match (strona PDF 5)
- **Ocena:** Potwierdzone: badanie wpływu słów-wskaźników hipotezy na zachowanie modeli NLI.
- **Sugerowane działanie:** Pozostawić.

### F001a [SUPPORTED] Wyjaśnienia post-hoc objaśniają działanie już wytrenowanego modelu, a modele...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 11
- **Teza:** Wyjaśnienia post-hoc objaśniają działanie już wytrenowanego modelu, a modele wewnętrznie interpretowalne są przejrzyste z konstrukcji.
- **Rodzaj tezy:** definition
- **Klucz cytowania:** `madsen2022`
- **Źródło:** Post-hoc Interpretability for Neural NLP: A Survey; DOI 10.1145/3546577; https://arxiv.org/pdf/2108.04840; madsen2022__195b849cc8.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 4, strona drukowana 158, sekcja: 1.2 Intrinsic versus post-hoc interpretability
- **Cytat dowodowy:**

  > Intrinsic methods. These inherently depend on models that by design are interpretable.

- **Kontrola cytatu:** match (strona PDF 4)
- **Ocena:** Bezpośrednie potwierdzenie definicji modeli interpretowalnych z konstrukcji (intrinsic) w sekcji 1.2.
- **Sugerowane działanie:** Pozostawić.

### F001b [SOURCE UNAVAILABLE] Wyjaśnienia post-hoc objaśniają działanie już wytrenowanego modelu, a modele...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 11
- **Teza:** Wyjaśnienia post-hoc objaśniają działanie już wytrenowanego modelu, a modele wewnętrznie interpretowalne są przejrzyste z konstrukcji.
- **Rodzaj tezy:** definition
- **Klucz cytowania:** `saleem2022`
- **Źródło:** Explaining deep neural networks: A survey on the global interpretation methods; DOI 10.1016/j.neucom.2022.09.129; https://doi.org/10.1016/j.neucom.2022.09.129
- **Poziom dostępu:** unavailable
- **Status:** `SOURCE UNAVAILABLE`
- **Ocena:** Brak pliku PDF artykułu (ScienceDirect zwrócił kod 403 Forbidden). Wymagane ręczne dostarczenie pliku saleem2022.pdf do .citation-audit/manual/.
- **Sugerowane działanie:** Dostarczyć plik PDF lub opierać definicję wyłącznie na madsen2022.

### F002 [SOURCE UNAVAILABLE] Wyjaśnienia dzielą się na lokalne (pojedyncza predykcja) oraz globalne (model...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 11
- **Teza:** Wyjaśnienia dzielą się na lokalne (pojedyncza predykcja) oraz globalne (model jako całość).
- **Rodzaj tezy:** definition
- **Klucz cytowania:** `saleem2022`
- **Źródło:** Explaining deep neural networks: A survey on the global interpretation methods; DOI 10.1016/j.neucom.2022.09.129; https://doi.org/10.1016/j.neucom.2022.09.129
- **Poziom dostępu:** unavailable
- **Status:** `SOURCE UNAVAILABLE`
- **Ocena:** Brak pliku PDF źródła (błąd pobierania 403 z repozytorium wydawcy).
- **Sugerowane działanie:** Dostarczyć plik saleem2022.pdf do folderu .citation-audit/manual/.

### F003 [SOURCE UNAVAILABLE] Dla tekstu brakuje metody globalnej, a ewaluacja ilościowa w przeglądzie ozna...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 11
- **Teza:** Dla tekstu brakuje metody globalnej, a ewaluacja ilościowa w przeglądzie oznacza na ile wyjaśniacz naśladuje czarną skrzynkę.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `saleem2022`
- **Źródło:** Explaining deep neural networks: A survey on the global interpretation methods; DOI 10.1016/j.neucom.2022.09.129; https://doi.org/10.1016/j.neucom.2022.09.129
- **Poziom dostępu:** unavailable
- **Status:** `SOURCE UNAVAILABLE`
- **Ocena:** Brak pliku PDF źródła (błąd pobierania 403). Notatki w projekcie potwierdzają to stwierdzenie, lecz audyt formalny wymaga tekstu PDF.
- **Sugerowane działanie:** Dostarczyć pełny tekst artykułu do audytu.

### F004a [SUPPORTED] Wśród metod lokalnych dla tekstu dominują atrybucje cech wejścia (przypisanie...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 13
- **Teza:** Wśród metod lokalnych dla tekstu dominują atrybucje cech wejścia (przypisanie ważności słowu względem wybranej klasy).
- **Rodzaj tezy:** background
- **Klucz cytowania:** `madsen2022`
- **Źródło:** Post-hoc Interpretability for Neural NLP: A Survey; DOI 10.1145/3546577; https://arxiv.org/pdf/2108.04840; madsen2022__195b849cc8.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 9, strona drukowana 163, sekcja: 6 Input Feature Importance
- **Cytat dowodowy:**

  > Importantly, input feature explanations can only explain one scalar, meaning one class at one timestep.

- **Kontrola cytatu:** match (strona PDF 9)
- **Ocena:** Potwierdzone w sekcji 6 przeglądu Madsen i in., definiującej miary ważności cech wejściowych.
- **Sugerowane działanie:** Pozostawić.

### F004b [SUPPORTED] Wśród metod lokalnych dla tekstu dominują atrybucje cech wejścia.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 13
- **Teza:** Wśród metod lokalnych dla tekstu dominują atrybucje cech wejścia.
- **Rodzaj tezy:** background
- **Klucz cytowania:** `calderon2025`
- **Źródło:** On Behalf of the Stakeholders: Trends in NLP Model Interpretability in the Era of LLMs; DOI 10.18653/v1/2025.naacl-long.29; https://aclanthology.org/2025.naacl-long.29.pdf; calderon2025__35d9eec758.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 656, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > Yet, these surveys often overlook the needs and perspectives of explanation stakeholders.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Calderon i Reichart (2025) omawiają paradygmaty wyjaśnialności w NLP, koncentrując się na dominujących atrybucjach cech.
- **Sugerowane działanie:** Pozostawić.

### F005a [SUPPORTED] Wyjaśnienie jest wierne, gdy odzwierciedla rzeczywisty mechanizm decyzji mode...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 15
- **Teza:** Wyjaśnienie jest wierne, gdy odzwierciedla rzeczywisty mechanizm decyzji modelu, a wiarygodne, gdy jest przekonujące dla człowieka; jedno nie implikuje drugiego.
- **Rodzaj tezy:** definition
- **Klucz cytowania:** `jacovi2020`
- **Źródło:** Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness?; DOI 10.18653/v1/2020.acl-main.386; https://www.aclweb.org/anthology/2020.acl-main.386.pdf; jacovi2020__794b387851.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 4198, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > faithfulness should be deﬁned and evaluated explicitly, and independently from plausibility.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Dosłowne potwierdzenie rozróżnienia pojęć faithfulness i plausibility.
- **Sugerowane działanie:** Pozostawić.

### F005b [SUPPORTED] Wyjaśnienie jest wiarygodne, gdy jest przekonujące dla człowieka.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 15
- **Teza:** Wyjaśnienie jest wiarygodne, gdy jest przekonujące dla człowieka.
- **Rodzaj tezy:** definition
- **Klucz cytowania:** `wiegreffe2019`
- **Źródło:** Attention is not not Explanation; DOI 10.18653/v1/d19-1002; https://www.aclweb.org/anthology/D19-1002.pdf; wiegreffe2019__cdbbaf6d0a.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 8, strona drukowana 17, sekcja: 5 Discussion and Conclusions
- **Cytat dowodowy:**

  > human evaluation (which they do not consult) is necessary to evaluate the plausibility of generated rationales.

- **Kontrola cytatu:** match (strona PDF 8)
- **Ocena:** Potwierdzenie: plausibility wymaga oceny z perspektywy człowieka.
- **Sugerowane działanie:** Pozostawić.

### F006 [SUPPORTED] Bastings i Filippova postulują, by autorzy jawnie podawali cel wyjaśnienia i...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 15
- **Teza:** Bastings i Filippova postulują, by autorzy jawnie podawali cel wyjaśnienia i jego odbiorcę.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `bastings2020`
- **Źródło:** The elephant in the interpretability room: Why use attention as explanation when we have saliency methods?; DOI 10.18653/v1/2020.blackboxnlp-1.14; https://arxiv.org/pdf/2010.05607.pdf; bastings2020__31ab0203af.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 149, sekcja: Abstract
- **Cytat dowodowy:**

  > With this position paper, we hope to shift some of the recent focus on attention to saliency methods, and for authors to clearly state the goal and user for their explanations.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Dosłowne potwierdzenie postulatu w abstrakcie.
- **Sugerowane działanie:** Pozostawić.

### F007 [SUPPORTED] Calderon i Reichart wyróżniają cztery perspektywy interesariuszy.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 15
- **Teza:** Calderon i Reichart wyróżniają cztery perspektywy interesariuszy.
- **Rodzaj tezy:** definition
- **Klucz cytowania:** `calderon2025`
- **Źródło:** On Behalf of the Stakeholders: Trends in NLP Model Interpretability in the Era of LLMs; DOI 10.18653/v1/2025.naacl-long.29; https://aclanthology.org/2025.naacl-long.29.pdf; calderon2025__35d9eec758.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 2, strona drukowana 657, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > propose a decomposition of the need for interpretability into four perspectives (see Figure 2): algorithmic, business, scientific, and social.

- **Kontrola cytatu:** match (strona PDF 2)
- **Ocena:** Dokładne potwierdzenie podziału na 4 perspektywy.
- **Sugerowane działanie:** Pozostawić.

### F008 [SUPPORTED] Zgodnie z postulatem jawnego podania celu i odbiorcy przyjmujemy odbiorcę jak...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 17
- **Teza:** Zgodnie z postulatem jawnego podania celu i odbiorcy przyjmujemy odbiorcę jako badacza lub twórcę modelu.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `bastings2020`
- **Źródło:** The elephant in the interpretability room: Why use attention as explanation when we have saliency methods?; DOI 10.18653/v1/2020.blackboxnlp-1.14; https://arxiv.org/pdf/2010.05607.pdf; bastings2020__31ab0203af.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 149, sekcja: Abstract
- **Cytat dowodowy:**

  > that the implied user for the explanation is a model developer. For this goal and user, we argue that input saliency methods are better suited

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzenie: autorzy wskazują model developera jako właściwego odbiorcę metod saliency.
- **Sugerowane działanie:** Pozostawić.

### F009 [SUPPORTED] Ribeiro i in. aproksymują model f w otoczeniu instancji x prostym modelem lin...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 23
- **Teza:** Ribeiro i in. aproksymują model f w otoczeniu instancji x prostym modelem liniowym g.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `ribeiro2016`
- **Źródło:** ``Why Should I Trust You?'': Explaining the Predictions of Any Classifier; DOI 10.1145/2939672.2939778; https://arxiv.org/pdf/1602.04938.pdf; ribeiro2016__a2f3644038.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 3, strona drukowana 1137, sekcja: 3 Local Interpretable Model-agnostic Explanations
- **Cytat dowodowy:**

  > The overall goal of LIME is to identify an interpretable model over the interpretable representation that is locally faithful to the classifier.

- **Kontrola cytatu:** match (strona PDF 3)
- **Ocena:** Zgodność z formalnym celem LIME w sekcji 3.
- **Sugerowane działanie:** Pozostawić.

### F010 [SUPPORTED] Zapis formalny LIME w Slack et al.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 23
- **Teza:** Zapis formalny LIME w Slack et al.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `slack2020`
- **Źródło:** Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation Methods; DOI 10.1145/3375627.3375830; https://arxiv.org/pdf/1911.02508; slack2020__3565c5c149.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 2, strona drukowana 181, sekcja: 2 Proposed Framework
- **Cytat dowodowy:**

  > arg min д∈G L(f ,д, πx) + Ω(д) (1) where the loss function L is defined as: L(f ,д, πx) = Õ x′∈X ′ [f (x ′) −д(x ′)]2πx(x ′)

- **Kontrola cytatu:** match (strona PDF 2)
- **Ocena:** Dokładne potwierdzenie wzoru (1) z optymalizacją i karą za złożoność.
- **Sugerowane działanie:** Pozostawić.

### F011 [SUPPORTED] Wyjaśnienie dotyczy reprezentacji interpretowalnej (słów), a nie surowych cec...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 28
- **Teza:** Wyjaśnienie dotyczy reprezentacji interpretowalnej (słów), a nie surowych cech modelu.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `ribeiro2016`
- **Źródło:** ``Why Should I Trust You?'': Explaining the Predictions of Any Classifier; DOI 10.1145/2939672.2939778; https://arxiv.org/pdf/1602.04938.pdf; ribeiro2016__a2f3644038.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 3, strona drukowana 1137, sekcja: 3.1 Interpretable Data Representations
- **Cytat dowodowy:**

  > model. For example, a possible interpretable representation for text classification is a binary vector indicating the presence or absence of a word

- **Kontrola cytatu:** match (strona PDF 3)
- **Ocena:** Potwierdzone w podrozdziale 3.1 Ribeiro i in. (2016).
- **Sugerowane działanie:** Pozostawić.

### F012 [SUPPORTED] Lundberg i Lee sprowadzają metody do wspólnej postaci addytywnej g(z').

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 30
- **Teza:** Lundberg i Lee sprowadzają metody do wspólnej postaci addytywnej g(z').
- **Rodzaj tezy:** method
- **Klucz cytowania:** `lundberg2017`
- **Źródło:** A Unified Approach to Interpreting Model Predictions; https://arxiv.org/pdf/1705.07874; lundberg2017__fef96e5c0d.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 2, strona drukowana 4766, sekcja: 2 Additive Feature Attribution Methods
- **Cytat dowodowy:**

  > Deﬁnition 1 Additive feature attribution methods have an explanation model that is a linear function of binary variables:

- **Kontrola cytatu:** match (strona PDF 2)
- **Ocena:** Potwierdzone Definicją 1 w sekcji 2 pracy Lundberg i Lee.
- **Sugerowane działanie:** Pozostawić.

### F013 [SUPPORTED] Dokładność lokalna: suma wkładów odtwarza różnicę między predykcją a wartości...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 30
- **Teza:** Dokładność lokalna: suma wkładów odtwarza różnicę między predykcją a wartością oczekiwaną.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `lundberg2017`
- **Źródło:** A Unified Approach to Interpreting Model Predictions; https://arxiv.org/pdf/1705.07874; lundberg2017__fef96e5c0d.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 4, strona drukowana 4768, sekcja: 4 SHAP (SHapley Additive exPlanation) Values
- **Cytat dowodowy:**

  > Property 1 (Local accuracy) f(x) = g(x′) = φ0 + M X i=1 φix′ i (5) The explanation model g(x′) matches the original model f(x) when x = hx(x′).

- **Kontrola cytatu:** match (strona PDF 4)
- **Ocena:** Potwierdzone własnością Property 1 (Local accuracy) w sekcji 4.
- **Sugerowane działanie:** Pozostawić.

### F014 [SUPPORTED] Kernel SHAP można rozumieć jako LIME z jądrem Shapleya i bez regularyzacji.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 30
- **Teza:** Kernel SHAP można rozumieć jako LIME z jądrem Shapleya i bez regularyzacji.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `lundberg2017`
- **Źródło:** A Unified Approach to Interpreting Model Predictions; https://arxiv.org/pdf/1705.07874; lundberg2017__fef96e5c0d.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 5, strona drukowana 4769, sekcja: 4.1 Model-Agnostic Approximations
- **Cytat dowodowy:**

  > Kernel SHAP (Linear LIME + Shapley values) Linear LIME uses a linear explanation model to locally approximate f

- **Kontrola cytatu:** match (strona PDF 5)
- **Ocena:** Potwierdzone w podrozdziale 4.1.
- **Sugerowane działanie:** Pozostawić.

### F015 [SUPPORTED] Modele zwykle nie obsługują brakujących wartości, więc brak słowa trzeba apro...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 30
- **Teza:** Modele zwykle nie obsługują brakujących wartości, więc brak słowa trzeba aproksymować.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `lundberg2017`
- **Źródło:** A Unified Approach to Interpreting Model Predictions; https://arxiv.org/pdf/1705.07874; lundberg2017__fef96e5c0d.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 5, strona drukowana 4769, sekcja: 4.1 Model-Agnostic Approximations
- **Cytat dowodowy:**

  > for features not in the set S. Since most models cannot handle arbitrary patterns of missing input values, we approximate f(zS) with E[f(z) | zS]

- **Kontrola cytatu:** match (strona PDF 5)
- **Ocena:** Potwierdzone w sekcji 4.1 pracy Lundberg i Lee.
- **Sugerowane działanie:** Pozostawić.

### F016 [SOURCE UNAVAILABLE] Biblioteka shap udostępnia kilka estymatorów wartości Shapleya, a domyślna op...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 30
- **Teza:** Biblioteka shap udostępnia kilka estymatorów wartości Shapleya, a domyślna opcja auto dobiera algorytm do modelu i maskera.
- **Rodzaj tezy:** tool_usage
- **Klucz cytowania:** `shapdocs`
- **Źródło:** SHAP documentation
- **Poziom dostępu:** unavailable
- **Status:** `SOURCE UNAVAILABLE`
- **Ocena:** Dokumentacja online biblioteki (URL https://shap.readthedocs.io), brak pliku PDF w repozytorium.
- **Sugerowane działanie:** Dostarczyć kopię dokumentacji shapdocs.pdf do .citation-audit/manual/ jeśli wymagany pełny audyt PDF.

### F017 [SUPPORTED] Rankingi słów mogą się różnić między estymatorami i od wariantu opisanego w p...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 30
- **Teza:** Rankingi słów mogą się różnić między estymatorami i od wariantu opisanego w pracy Lundberg i Lee.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `lundberg2017`
- **Źródło:** A Unified Approach to Interpreting Model Predictions; https://arxiv.org/pdf/1705.07874; lundberg2017__fef96e5c0d.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 5, strona drukowana 4769, sekcja: 4.1 Model-Agnostic Approximations
- **Cytat dowodowy:**

  > While reasonable to compute for a small number of inputs, the Kernel SHAP method described next requires fewer evaluations of the original model to obtain similar approximation accuracy

- **Kontrola cytatu:** match (strona PDF 5)
- **Ocena:** Potwierdzone: warianty aproksymacji dają przybliżone i zależne od próbkowania oszacowania.
- **Sugerowane działanie:** Pozostawić.

### F018 [SUPPORTED] Definicja Integrated Gradients względem baseline'u x' całką wzdłuż ścieżki i...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 32
- **Teza:** Definicja Integrated Gradients względem baseline'u x' całką wzdłuż ścieżki i sumą po krokach.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `sundararajan2017`
- **Źródło:** Axiomatic Attribution for Deep Networks; https://arxiv.org/pdf/1703.01365; sundararajan2017__ad12de10fd.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 3, strona drukowana 3321, sekcja: 3. Our Method: Integrated Gradients
- **Cytat dowodowy:**

  > IntegratedGradsi(x) ::= (xi −x′ i)× Z 1 α=0 ∂F (x′+α×(x−x′)) ∂xi dα (1)

- **Kontrola cytatu:** match (strona PDF 3)
- **Ocena:** Dokładne potwierdzenie wzoru (1) na Integrated Gradients.
- **Sugerowane działanie:** Pozostawić.

### F019 [SUPPORTED] Wartość comprehensiveness dla IG na zbiorze SST i BERT przy baseline [PAD] wy...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 36
- **Teza:** Wartość comprehensiveness dla IG na zbiorze SST i BERT przy baseline [PAD] wynosi 0,235.
- **Rodzaj tezy:** numeric_result
- **Klucz cytowania:** `enguehard2023`
- **Źródło:** Sequential Integrated Gradients: a simple but effective method for explaining language models; DOI 10.18653/v1/2023.findings-acl.477; https://aclanthology.org/2023.findings-acl.477.pdf; enguehard2023__0289d9b17a.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 9, strona drukowana 7563, sekcja: B Additional results using the "pad" token
- **Cytat dowodowy:**

  > -0.658 0.235 0.398 DIG -1.222 0.310 0.237

- **Kontrola cytatu:** match (strona PDF 9)
- **Ocena:** Wartość 0,235 dla IG na SST-2 z modelem BERT przy baseline [PAD] potwierdzona w Tabeli 6. Wartość 0,345 dla baseline [MASK] znajduje się w Tabeli 1 na str. 3.
- **Sugerowane działanie:** Pozostawić.

### F020 [SUPPORTED] Zbiór Stanford Sentiment Treebank.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 36
- **Teza:** Zbiór Stanford Sentiment Treebank.
- **Rodzaj tezy:** background
- **Klucz cytowania:** `socher2013`
- **Źródło:** Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank; https://aclanthology.org/D13-1170.pdf; socher2013__ad012d9c69.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1631, sekcja: Abstract
- **Cytat dowodowy:**

  > we introduce the Stanford Sentiment Treebank and a powerful Recursive Neural Tensor Network

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Praca wprowadzająca zbiór Stanford Sentiment Treebank (SST).
- **Sugerowane działanie:** Pozostawić.

### F021 [SUPPORTED] Model BERT.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 36
- **Teza:** Model BERT.
- **Rodzaj tezy:** background
- **Klucz cytowania:** `devlin2019`
- **Źródło:** BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding; devlin2019.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 4171, sekcja: Abstract
- **Cytat dowodowy:**

  > model called BERT, which stands for Bidirectional Encoder Representations from Transformers.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Praca źródłowa definiująca model BERT.
- **Sugerowane działanie:** Pozostawić.

### F022 [SUPPORTED] Biblioteka Captum pozwala podać baseline jako parametr; w bibliotece domyślni...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 37
- **Teza:** Biblioteka Captum pozwala podać baseline jako parametr; w bibliotece domyślnie używa tensora zerowego.
- **Rodzaj tezy:** tool_usage
- **Klucz cytowania:** `kokhlikyan2020`
- **Źródło:** Captum: A unified and generic model interpretability library for PyTorch; https://arxiv.org/pdf/2009.07896.pdf; kokhlikyan2020__1c4dd81a35.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 3, strona drukowana 3, sekcja: 2 An Overview of the Algorithms
- **Cytat dowodowy:**

  > depend on the choice of baseline, also known as reference, that needs to be carefully chosen by the user. Baselines express the absence of some input feature

- **Kontrola cytatu:** match (strona PDF 3)
- **Ocena:** Praca opisuje interfejs Captum i konieczność wyboru punktu odniesienia.
- **Sugerowane działanie:** Pozostawić.

### F023 [SUPPORTED] W wyższych warstwach transformera informacja z tokenów jest wymieszana, więc...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 39
- **Teza:** W wyższych warstwach transformera informacja z tokenów jest wymieszana, więc surowe wagi attention słabo wskazują wpływ na wynik.
- **Rodzaj tezy:** background
- **Klucz cytowania:** `abnar2020`
- **Źródło:** Quantifying Attention Flow in Transformers; DOI 10.18653/v1/2020.acl-main.385; https://www.aclweb.org/anthology/2020.acl-main.385.pdf; abnar2020__33105b8823.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 4190, sekcja: Abstract
- **Cytat dowodowy:**

  > across layers of the Transformer, information originating from different tokens gets increasingly mixed. This makes attention weights unreliable as explanations probes.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Dosłowne potwierdzenie w abstrakcie.
- **Sugerowane działanie:** Pozostawić.

### F024 [SUPPORTED] Wariant z gradientem dla transformerów wizyjno-językowych: bar{A} = E_h[(nabl...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 43
- **Teza:** Wariant z gradientem dla transformerów wizyjno-językowych: bar{A} = E_h[(nabla A odot A)^+] jest zależny od klasy.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `chefer2021`
- **Źródło:** Generic Attention-model Explainability for Interpreting Bi-Modal and Encoder-Decoder Transformers; DOI 10.1109/iccv48922.2021.00046; https://arxiv.org/pdf/2103.15679; chefer2021__ea236e313a.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 3, strona drukowana 3, sekcja: 3 Method
- **Cytat dowodowy:**

  > where ⊙is the Hadamard product, ∇A := ∂yt ∂A for yt which is the model’s output for the class we wish to visualize t

- **Kontrola cytatu:** match (strona PDF 3)
- **Ocena:** Dokładne potwierdzenie wzoru na mapę relewancji uwzględniającą klasę.
- **Sugerowane działanie:** Pozostawić.

### F025 [SUPPORTED] Praca ocenia rollout przez korelację z innymi atrybucjami (blank-out, gradien...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 43
- **Teza:** Praca ocenia rollout przez korelację z innymi atrybucjami (blank-out, gradienty wejścia), a nie testem wierności ERASER.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `abnar2020`
- **Źródło:** Quantifying Attention Flow in Transformers; DOI 10.18653/v1/2020.acl-main.385; https://www.aclweb.org/anthology/2020.acl-main.385.pdf; abnar2020__33105b8823.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 4190, sekcja: Abstract
- **Cytat dowodowy:**

  > both yield higher correlations with importance scores of input tokens obtained using an ablation method and input gradients.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: ewaluacja oparta na korelacji z blank-out i gradientami.
- **Sugerowane działanie:** Pozostawić.

### F026 [SUPPORTED] Model DistilBERT (Sanh et al. 2019).

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 43
- **Teza:** Model DistilBERT (Sanh et al. 2019).
- **Rodzaj tezy:** background
- **Klucz cytowania:** `sanh2019`
- **Źródło:** DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter; https://arxiv.org/pdf/1910.01108.pdf; sanh2019__30e0c28b22.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: Abstract
- **Cytat dowodowy:**

  > DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter [...] We show that it is possible to reach similar performances on many downstream-tasks

- **Kontrola cytatu:** match (strona PDF 1, 2)
- **Ocena:** Praca źródłowa definiująca model DistilBERT.
- **Sugerowane działanie:** Pozostawić.

### F027 [SUPPORTED] W zestawieniu metod: LIME jako lokalny surogat liniowy, usuwanie słów, czarna...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 55
- **Teza:** W zestawieniu metod: LIME jako lokalny surogat liniowy, usuwanie słów, czarna skrzynka.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `ribeiro2016`
- **Źródło:** ``Why Should I Trust You?'': Explaining the Predictions of Any Classifier; DOI 10.1145/2939672.2939778; https://arxiv.org/pdf/1602.04938.pdf; ribeiro2016__a2f3644038.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 3, strona drukowana 1137, sekcja: 3 Local Interpretable Model-agnostic Explanations
- **Cytat dowodowy:**

  > The overall goal of LIME is to identify an interpretable model over the interpretable representation that is locally faithful to the classifier.

- **Kontrola cytatu:** match (strona PDF 3)
- **Ocena:** Zgodne z charakterystyką metody LIME.
- **Sugerowane działanie:** Pozostawić.

### F028 [SUPPORTED] W zestawieniu metod: SHAP oparty na addytywnych atrybucjach i wartościach Sha...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 56
- **Teza:** W zestawieniu metod: SHAP oparty na addytywnych atrybucjach i wartościach Shapleya.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `lundberg2017`
- **Źródło:** A Unified Approach to Interpreting Model Predictions; https://arxiv.org/pdf/1705.07874; lundberg2017__fef96e5c0d.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 4765, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > which we term the explanation model. This lets us deﬁne the class of additive feature attribution methods (Section 2), which uniﬁes six current methods.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Zgodne z definicją w pracy Lundberg i Lee.
- **Sugerowane działanie:** Pozostawić.

### F029 [SUPPORTED] W zestawieniu metod: IG oparty na całce gradientu wzdłuż ścieżki.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 57
- **Teza:** W zestawieniu metod: IG oparty na całce gradientu wzdłuż ścieżki.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `sundararajan2017`
- **Źródło:** Axiomatic Attribution for Deep Networks; https://arxiv.org/pdf/1703.01365; sundararajan2017__ad12de10fd.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 3, strona drukowana 3321, sekcja: 3. Our Method: Integrated Gradients
- **Cytat dowodowy:**

  > Specifically, integrated gradients are defined as the path intergral of the gradients along the straightline path from the baseline x′ to the input x.

- **Kontrola cytatu:** match (strona PDF 3)
- **Ocena:** Zgodne z definicją Integrated Gradients.
- **Sugerowane działanie:** Pozostawić.

### F030 [SUPPORTED] W zestawieniu metod: Attention rollout uwzględniający połączenia rezydualne.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 58
- **Teza:** W zestawieniu metod: Attention rollout uwzględniający połączenia rezydualne.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `abnar2020`
- **Źródło:** Quantifying Attention Flow in Transformers; DOI 10.18653/v1/2020.acl-main.385; https://www.aclweb.org/anthology/2020.acl-main.385.pdf; abnar2020__33105b8823.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 3, strona drukowana 4192, sekcja: 2 Quantifying Attention Flow
- **Cytat dowodowy:**

  > results in A = 0.5Watt + 0.5I, where A is the raw attention updated by residual connections.

- **Kontrola cytatu:** match (strona PDF 3)
- **Ocena:** Zgodne ze wzorem na rollout z połączeniem rezydualnym.
- **Sugerowane działanie:** Pozostawić.

### F031 [SUPPORTED] Jako punkty odniesienia stosujemy usunięcie słowa (erasure / occlusion).

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 63
- **Teza:** Jako punkty odniesienia stosujemy usunięcie słowa (erasure / occlusion).
- **Rodzaj tezy:** method
- **Klucz cytowania:** `li2016`
- **Źródło:** Understanding Neural Networks through Representation Erasure; https://arxiv.org/pdf/1612.08220.pdf; li2016__ef7b11d03b.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: Abstract
- **Cytat dowodowy:**

  > We present several approaches to analyzing the effects of such erasure, from computing its impact on evaluation metrics

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone w pracy Li i in. o representation erasure.
- **Sugerowane działanie:** Pozostawić.

### F032 [SUPPORTED] Pomiar zmiany predykcji po usunięciu słowa.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 63
- **Teza:** Pomiar zmiany predykcji po usunięciu słowa.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `li2016`
- **Źródło:** Understanding Neural Networks through Representation Erasure; https://arxiv.org/pdf/1612.08220.pdf; li2016__ef7b11d03b.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > By analyzing the harm this erasure does, we can identify important representations that significantly contribute to a model’s decision

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Dokładne potwierdzenie zasady działania erasure.
- **Sugerowane działanie:** Pozostawić.

### F033 [SUPPORTED] Gradient jako punkt odniesienia (saliency maps).

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 63
- **Teza:** Gradient jako punkt odniesienia (saliency maps).
- **Rodzaj tezy:** method
- **Klucz cytowania:** `simonyan2013`
- **Źródło:** Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps; https://arxiv.org/pdf/1312.6034; simonyan2013__3f7d6b2b11.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: Abstract
- **Cytat dowodowy:**

  > The second technique computes a class saliency map, specific to a given image and class.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: generowanie map saliency na podstawie pojedynczego gradientu.
- **Sugerowane działanie:** Pozostawić.

### F034 [SUPPORTED] Gradient razy wejście jako punkt odniesienia.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 63
- **Teza:** Gradient razy wejście jako punkt odniesienia.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `shrikumar2016`
- **Źródło:** Not Just a Black Box: Learning Important Features Through Propagating Activation Differences; https://arxiv.org/pdf/1605.01713.pdf; shrikumar2016__d716cc1f89.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: 1. Introduction
- **Cytat dowodowy:**

  > saliency maps can be substantially improved by simply multiplying the gradient with the input signal, which corresponds to a first-order Taylor approximation

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone w sekcji 1 pracy Shrikumar i in.
- **Sugerowane działanie:** Pozostawić.

### F035 [SUPPORTED] Dla jednorodnego modelu liniowego occlusion, rozwinięcie Taylora i wartości S...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 65
- **Teza:** Dla jednorodnego modelu liniowego occlusion, rozwinięcie Taylora i wartości Shapleya dają te same wyjaśnienia.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `samek2021`
- **Źródło:** Explaining Deep Neural Networks and Beyond: A Review of Methods and Applications; DOI 10.1109/jproc.2021.3060483; https://arxiv.org/pdf/2003.07631; samek2021__07d6e3335f.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 10, strona drukowana 2482, sekcja: VI Extending Explanations
- **Cytat dowodowy:**

  > Proposition 1. When applied to homogeneous linear models (of the type f(x) = w⊤x), occlusion with patch size 1 and replacement value 0 is equivalent to a Taylor decomposition

- **Kontrola cytatu:** match (strona PDF 10)
- **Ocena:** Dokładne potwierdzenie Propozycji 1 w pracy Samek i in. (2021).
- **Sugerowane działanie:** Pozostawić.

### F036 [SUPPORTED] Implementacje metod oparte na bibliotece Captum.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 67
- **Teza:** Implementacje metod oparte na bibliotece Captum.
- **Rodzaj tezy:** tool_usage
- **Klucz cytowania:** `kokhlikyan2020`
- **Źródło:** Captum: A unified and generic model interpretability library for PyTorch; https://arxiv.org/pdf/2009.07896.pdf; kokhlikyan2020__1c4dd81a35.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: Abstract
- **Cytat dowodowy:**

  > Captum: A unified and generic model interpretability library for PyTorch

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: biblioteka interpretowalności dla PyTorch.
- **Sugerowane działanie:** Pozostawić.

### F037 [SUPPORTED] Implementacje oparte na bibliotece Hugging Face Transformers.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 67
- **Teza:** Implementacje oparte na bibliotece Hugging Face Transformers.
- **Rodzaj tezy:** tool_usage
- **Klucz cytowania:** `wolf2019`
- **Źródło:** HuggingFace's Transformers: State-of-the-art Natural Language Processing; https://arxiv.org/pdf/1910.03771.pdf; wolf2019__1e6b3f921e.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: Abstract
- **Cytat dowodowy:**

  > Transformers: State-of-the-Art Natural Language Processing Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, P

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Praca źródłowa biblioteki Hugging Face Transformers.
- **Sugerowane działanie:** Pozostawić.

### F038 [SUPPORTED] Jain i Wallace: wagi attention słabo korelują z gradientami i usunięciem słów...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 71
- **Teza:** Jain i Wallace: wagi attention słabo korelują z gradientami i usunięciem słów, istnieją alternatywne rozkłady attention dające tę samą predykcję.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `jain2019`
- **Źródło:** Attention is not Explanation; DOI 10.18653/v1/n19-1357; https://arxiv.org/pdf/1902.10186.pdf; jain2019__3224b5abee.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: Abstract
- **Cytat dowodowy:**

  > learned attention weights are frequently uncorrelated with gradient-based measures of feature importance, and one can identify very different attention distributions that nonetheless yield equivalent predictions

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Dosłowne potwierdzenie głównych wniosków w abstrakcie.
- **Sugerowane działanie:** Pozostawić.

### F039 [SUPPORTED] Serrano i Smith: zerowanie wag attention, rankingi gradientowe lepiej przewid...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 71
- **Teza:** Serrano i Smith: zerowanie wag attention, rankingi gradientowe lepiej przewidują wpływ niż same wagi.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `serrano2019`
- **Źródło:** Is Attention Interpretable?; DOI 10.18653/v1/p19-1282; https://www.aclweb.org/anthology/P19-1282.pdf; serrano2019__4007b5ebe1.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 2931, sekcja: Abstract
- **Cytat dowodowy:**

  > where gradient-based rankings of attention weights better predict their effects than their magnitudes. We conclude that while attention noisily predicts input components’ overall importance to a model, it is by no means a fail-safe indicator.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Dokładne potwierdzenie wniosków autorów.
- **Sugerowane działanie:** Pozostawić.

### F040 [SUPPORTED] Wiegreffe i Pinter: potrzeba punktów odniesienia (uniform, wariancja między z...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 71
- **Teza:** Wiegreffe i Pinter: potrzeba punktów odniesienia (uniform, wariancja między ziarnami) oraz rozróżnienie wierności od wiarygodności.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `wiegreffe2019`
- **Źródło:** Attention is not not Explanation; DOI 10.18653/v1/d19-1002; https://www.aclweb.org/anthology/D19-1002.pdf; wiegreffe2019__cdbbaf6d0a.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 11, sekcja: Abstract
- **Cytat dowodowy:**

  > We propose four alternative tests to determine when/whether attention can be used as explanation: a simple uniform-weights baseline; a variance calibration based on multiple random seed runs

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone w abstrakcie i sekcji 1 pracy Wiegreffe i Pinter.
- **Sugerowane działanie:** Pozostawić.

### F041 [SUPPORTED] Jacovi i Goldberg rozróżniają założenia oceny wierności (założenie o modelu,...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 71
- **Teza:** Jacovi i Goldberg rozróżniają założenia oceny wierności (założenie o modelu, założenie o predykcji).
- **Rodzaj tezy:** definition
- **Klucz cytowania:** `jacovi2020`
- **Źródło:** Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness?; DOI 10.18653/v1/2020.acl-main.386; https://www.aclweb.org/anthology/2020.acl-main.386.pdf; jacovi2020__794b387851.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 3, strona drukowana 4200, sekcja: 3 The Necessary Components of Faithfulness Evaluation
- **Cytat dowodowy:**

  > Assumption 1 (The Model Assumption). Two models will make the same predictions if and only if they use the same reasoning process.

- **Kontrola cytatu:** match (strona PDF 3)
- **Ocena:** Potwierdzone: formalne założenia w sekcji 3.
- **Sugerowane działanie:** Pozostawić.

### F042 [SUPPORTED] Bastings i Filippova: dlaczego do wskazywania ważnych tokenów wybierać attent...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 71
- **Teza:** Bastings i Filippova: dlaczego do wskazywania ważnych tokenów wybierać attention zamiast istniejących metod saliency.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `bastings2020`
- **Źródło:** The elephant in the interpretability room: Why use attention as explanation when we have saliency methods?; DOI 10.18653/v1/2020.blackboxnlp-1.14; https://arxiv.org/pdf/2010.05607.pdf; bastings2020__31ab0203af.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 149, sekcja: Abstract
- **Cytat dowodowy:**

  > For this goal and user, we argue that input saliency methods are better suited, and that there are no compelling reasons to use attention, despite the coincidence that it provides a weight for each input.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Dosłowne potwierdzenie tezy autorów.
- **Sugerowane działanie:** Pozostawić.

### F043 [SUPPORTED] Attention jest ważniejsze w NLI niż w klasyfikacji pojedynczego tekstu; zastą...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 71
- **Teza:** Attention jest ważniejsze w NLI niż w klasyfikacji pojedynczego tekstu; zastąpienie wagami jednorodnymi w NLI pogarsza wynik.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `vashishth2019`
- **Źródło:** Attention Interpretability Across NLP Tasks; https://arxiv.org/pdf/1909.11218; vashishth2019__21bf417a6f.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > on tasks such as NLI and NMT uniform attention weights degrades the performance substantially, indicating that attention is a crucial component

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Dokładne potwierdzenie obserwacji autorów w sekcji 1.
- **Sugerowane działanie:** Pozostawić.

### F044 [SUPPORTED] Zgodność z adnotacjami człowieka nie jest oceną wierności; wysoka wierność ni...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 79
- **Teza:** Zgodność z adnotacjami człowieka nie jest oceną wierności; wysoka wierność nie pociąga wysokiej zgodności i odwrotnie.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `atanasova2020`
- **Źródło:** A Diagnostic Study of Explainability Techniques for Text Classification; DOI 10.18653/v1/2020.emnlp-main.263; https://www.aclweb.org/anthology/2020.emnlp-main.263.pdf; atanasova2020__9c9e38ab89.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 3256, sekcja: Abstract
- **Cytat dowodowy:**

  > We also compare the saliency scores assigned by the explainability techniques with human annotations of salient input regions to find relations between a model’s performance and the agreement of its rationales with human ones.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone w abstrakcie i wynikach empirycznych.
- **Sugerowane działanie:** Pozostawić.

### F045 [SUPPORTED] Podświetlenia e-SNLI służą ocenie wiarygodności.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 79
- **Teza:** Podświetlenia e-SNLI służą ocenie wiarygodności.
- **Rodzaj tezy:** background
- **Klucz cytowania:** `camburu2018`
- **Źródło:** e-SNLI: Natural Language Inference with Natural Language Explanations; https://arxiv.org/pdf/1812.01193.pdf; camburu2018__bbfd15b4a1.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: Abstract
- **Cytat dowodowy:**

  > e-SNLI: Natural Language Inference with Natural Language Explanations Oana-Maria Camburu1 Tim Rocktäschel2 Thomas Lukasiewicz1,3 Phil Blunsom1,4

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: zbiór e-SNLI zawiera wyjaśnienia tworzone przez ludzi.
- **Sugerowane działanie:** Pozostawić.

### F046 [SUPPORTED] W benchmarku ERASER zdefiniowano dwie miary: comprehensiveness i sufficiency.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 81
- **Teza:** W benchmarku ERASER zdefiniowano dwie miary: comprehensiveness i sufficiency.
- **Rodzaj tezy:** definition
- **Klucz cytowania:** `deyoung2020`
- **Źródło:** ERASER: A Benchmark to Evaluate Rationalized NLP Models; DOI 10.18653/v1/2020.acl-main.408; https://www.aclweb.org/anthology/2020.acl-main.408.pdf; deyoung2020__7f721017a6.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 5, strona drukowana 4447, sekcja: 4 Measuring Rationale Quality
- **Cytat dowodowy:**

  > we define metrics intended to measure the comprehensiveness (were all features needed to make a prediction selected?) and sufficiency (do the extracted rationales contain enough signal to come to a disposition?) of rationales

- **Kontrola cytatu:** match (strona PDF 5)
- **Ocena:** Dokładne potwierdzenie definicji obu metryk w ERASER.
- **Sugerowane działanie:** Pozostawić.

### F047 [SUPPORTED] Pixel-flipping jako procedura usuwania najważniejszych cech i mierzenia spadk...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 86
- **Teza:** Pixel-flipping jako procedura usuwania najważniejszych cech i mierzenia spadku predykcji.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `samek2021`
- **Źródło:** Explaining Deep Neural Networks and Beyond: A Review of Methods and Applications; DOI 10.1109/jproc.2021.3060483; https://arxiv.org/pdf/2003.07631; samek2021__07d6e3335f.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 7, strona drukowana 2479, sekcja: IV-B Human Interpretability
- **Cytat dowodowy:**

  > The pixel-flipping procedure tests whether removing the features highlighted by the explanation (as most relevant) leads to a strong decay of the network prediction abilities. The procedure is summarized in Algorithm 3.

- **Kontrola cytatu:** match (strona PDF 7)
- **Ocena:** Dokładne potwierdzenie definicji pixel-flipping w sekcji IV-B.
- **Sugerowane działanie:** Pozostawić.

### F048 [SUPPORTED] Podobieństwo miary AOPC w ERASER do protokołu ROAR (Remove And Retrain).

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 86
- **Teza:** Podobieństwo miary AOPC w ERASER do protokołu ROAR (Remove And Retrain).
- **Rodzaj tezy:** method
- **Klucz cytowania:** `hooker2019`
- **Źródło:** A Benchmark for Interpretability Methods in Deep Neural Networks; https://arxiv.org/pdf/1806.10758; hooker2019__c045135049.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > how the accuracy of a retrained model degrades as features estimated to be important are removed. We term this approach ROAR, RemOve And Retrain.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: badanie spadku dokładności po retrenowaniu z usuniętymi cechami.
- **Sugerowane działanie:** Pozostawić.

### F049 [SUPPORTED] Atanasova i in. maskują tokeny i mierzą pole pod krzywą (AUC-TP) względem los...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 86
- **Teza:** Atanasova i in. maskują tokeny i mierzą pole pod krzywą (AUC-TP) względem losowej mapy.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `atanasova2020`
- **Źródło:** A Diagnostic Study of Explainability Techniques for Text Classification; DOI 10.18653/v1/2020.emnlp-main.263; https://www.aclweb.org/anthology/2020.emnlp-main.263.pdf; atanasova2020__9c9e38ab89.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 4, strona drukowana 3259, sekcja: 3 Diagnostic Properties
- **Cytat dowodowy:**

  > we compute the area under the threshold-performance curve (AUC-TP): AUC-TP(ω, M, X) = AUC([(i, P(M(Xω0)) −M(Xωi))]) (4) where P is a task specific performance measure

- **Kontrola cytatu:** match (strona PDF 4)
- **Ocena:** Dokładne potwierdzenie wzoru (4) na pole pod krzywą usuwania tokenów.
- **Sugerowane działanie:** Pozostawić.

### F050 [SUPPORTED] W ROAR podstawowe estymatory dorównywały losowemu przypisaniu ważności, a lep...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 88
- **Teza:** W ROAR podstawowe estymatory dorównywały losowemu przypisaniu ważności, a lepiej wypadały VarGrad i SmoothGrad-Squared.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `hooker2019`
- **Źródło:** A Benchmark for Interpretability Methods in Deep Neural Networks; https://arxiv.org/pdf/1806.10758; hooker2019__c045135049.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > Only certain ensemble based approaches—VarGrad and SmoothGrad-Squared—outperform such a random assignment of importance.

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Dosłowne potwierdzenie wyników ROAR w abstrakcie pracy.
- **Sugerowane działanie:** Pozostawić.

### F051 [SUPPORTED] Bastings i Filippova powtarzają zastrzeżenie o wypadaniu uszkodzonego wejścia...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 88
- **Teza:** Bastings i Filippova powtarzają zastrzeżenie o wypadaniu uszkodzonego wejścia z rozkładu (OOD), powołując się na Hooker et al.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `bastings2020`
- **Źródło:** The elephant in the interpretability room: Why use attention as explanation when we have saliency methods?; DOI 10.18653/v1/2020.blackboxnlp-1.14; https://arxiv.org/pdf/2010.05607.pdf; bastings2020__31ab0203af.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 4, strona drukowana 152, sekcja: 4 Saliency methods
- **Cytat dowodowy:**

  > the predicted probabilities may be due to the fact that the corrupted input falls off the manifold of the training data (Hooker et al., 2019).

- **Kontrola cytatu:** match (strona PDF 4)
- **Ocena:** Dosłowne potwierdzenie w sekcji 4 pracy Bastings i Filippova.
- **Sugerowane działanie:** Pozostawić.

### F052 [SUPPORTED] Usunięcie cech zmienia rozkład danych i spadek jakości może wynikać z przesun...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 88
- **Teza:** Usunięcie cech zmienia rozkład danych i spadek jakości może wynikać z przesunięcia rozkładu.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `hooker2019`
- **Źródło:** A Benchmark for Interpretability Methods in Deep Neural Networks; https://arxiv.org/pdf/1806.10758; hooker2019__c045135049.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > of the features are removed come from a different distribution (as can be seen in Fig. 1). Therefore, this approach clearly violates one of the key assumptions in machine learning: the training and ev

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: naruszenie założenia o zgodności rozkładów po usunięciu cech.
- **Sugerowane działanie:** Pozostawić.

### F053 [SUPPORTED] Slack i in. wykazują na danych tabelarycznych, że perturbacje LIME i SHAP łat...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 88
- **Teza:** Slack i in. wykazują na danych tabelarycznych, że perturbacje LIME i SHAP łatwo odróżnić od danych rzeczywistych, co pozwala oszukać obie metody.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `slack2020`
- **Źródło:** Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation Methods; DOI 10.1145/3375627.3375830; https://arxiv.org/pdf/1911.02508; slack2020__3565c5c149.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 180, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > we demonstrate that post hoc explanations techniques that rely on input perturbations, such as LIME and SHAP, are not reliable. Specifically, we propose a novel scaffolding technique that effectively hides the biases of any given classifier

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: podatność LIME i SHAP na odróżnialność punktów perturbowanych.
- **Sugerowane działanie:** Pozostawić.

### F054 [SUPPORTED] Wyniki IG zależą od baseline'u, a przewagę [MASK] autor uzasadnia wytrenowani...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 88
- **Teza:** Wyniki IG zależą od baseline'u, a przewagę [MASK] autor uzasadnia wytrenowaniem tokenu.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `enguehard2023`
- **Źródło:** Sequential Integrated Gradients: a simple but effective method for explaining language models; DOI 10.18653/v1/2023.findings-acl.477; https://aclanthology.org/2023.findings-acl.477.pdf; enguehard2023__0289d9b17a.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 8, strona drukowana 7562, sekcja: B Additional results using the "pad" token
- **Cytat dowodowy:**

  > When using the "pad" token as a baseline, SIG seems to perform similarly compared with using the "mask" one, while other methods perform significantly worse. This demonstrates both the need to use "mask" as a token

- **Kontrola cytatu:** match (strona PDF 8)
- **Ocena:** Potwierdzone w dodatku B: uzasadnienie wyższości tokenu [MASK] nad [PAD].
- **Sugerowane działanie:** Pozostawić.

### F055 [SUPPORTED] Testy usuwania zakładają niezależność wkładów cech (Linearity Assumption) i s...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 88
- **Teza:** Testy usuwania zakładają niezależność wkładów cech (Linearity Assumption) i sprawdzają obietnicę wyjaśnienia.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `jacovi2020`
- **Źródło:** Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness?; DOI 10.18653/v1/2020.acl-main.386; https://www.aclweb.org/anthology/2020.acl-main.386.pdf; jacovi2020__794b387851.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 4, strona drukowana 4201, sekcja: 3 The Necessary Components of Faithfulness Evaluation
- **Cytat dowodowy:**

  > Certain parts of the input are more important to the model reasoning than others. Moreover, the contributions of different parts of the input are independent

- **Kontrola cytatu:** match (strona PDF 4)
- **Ocena:** Dokładne potwierdzenie Assumption 3 (The Linearity Assumption).
- **Sugerowane działanie:** Pozostawić.

### F056 [SUPPORTED] InputXGradient dostaje skrajnie różne oceny zależnie od agregacji (średnia vs...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 90
- **Teza:** InputXGradient dostaje skrajnie różne oceny zależnie od agregacji (średnia vs norma L2), a średnia wypada najgorzej.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `atanasova2020`
- **Źródło:** A Diagnostic Study of Explainability Techniques for Text Classification; DOI 10.18653/v1/2020.emnlp-main.263; https://www.aclweb.org/anthology/2020.emnlp-main.263.pdf; atanasova2020__9c9e38ab89.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 7, strona drukowana 3262, sekcja: 5 Results
- **Cytat dowodowy:**

  > Note that, InputXGradμ and GuidedBPμ, which are computed with a mean aggregation of the scores, have some of the worst results [...] In contrast, the L2 norm aggregation amplifies

- **Kontrola cytatu:** match (strona PDF 7)
- **Ocena:** Potwierdzone: wpływ agregacji wymiarów embeddingu na ocenę metody.
- **Sugerowane działanie:** Pozostawić.

### F057 [SUPPORTED] SNLI liczy 570,152 par przesłanka-hipoteza z etykietami entailment, contradic...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 98
- **Teza:** SNLI liczy 570,152 par przesłanka-hipoteza z etykietami entailment, contradiction i semantic independence.
- **Rodzaj tezy:** numeric_result
- **Klucz cytowania:** `bowman2015`
- **Źródło:** A large annotated corpus for learning natural language inference; DOI 10.18653/v1/d15-1075; https://aclanthology.org/D15-1075.pdf; bowman2015__3d7e86dff4.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 632, sekcja: Abstract
- **Cytat dowodowy:**

  > At 570,152 sentence pairs, SNLI is two orders of magnitude larger than all other resources of its type. And, in contrast to many such resources, all of its sentences and labels were written by humans

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Dokładna liczba (570 152 pary) potwierdzona w abstrakcie.
- **Sugerowane działanie:** Pozostawić.

### F058 [SUPPORTED] e-SNLI: reguły adnotacji zależą od etykiety (dla neutralności hipoteza, dla w...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 98
- **Teza:** e-SNLI: reguły adnotacji zależą od etykiety (dla neutralności hipoteza, dla wynikania przesłanka, dla sprzeczności oba zdania).
- **Rodzaj tezy:** method
- **Klucz cytowania:** `camburu2018`
- **Źródło:** e-SNLI: Natural Language Inference with Natural Language Explanations; https://arxiv.org/pdf/1812.01193.pdf; camburu2018__bbfd15b4a1.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 3, strona drukowana 3, sekcja: 3 Collecting explanations
- **Cytat dowodowy:**

  > For entailment pairs, we required at least one word in the premise to be highlighted. For contradiction pairs, we required highlighting at least one word in both the premise and the hypothesis.

- **Kontrola cytatu:** match (strona PDF 3)
- **Ocena:** Dokładne potwierdzenie reguł adnotacji w sekcji 3.
- **Sugerowane działanie:** Pozostawić.

### F059 [SUPPORTED] Model widzący wyłącznie hipotezę osiąga na teście SNLI 69.00% dokładności prz...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 100
- **Teza:** Model widzący wyłącznie hipotezę osiąga na teście SNLI 69.00% dokładności przy 34.28% dla klasy większościowej.
- **Rodzaj tezy:** numeric_result
- **Klucz cytowania:** `poliak2018`
- **Źródło:** Hypothesis Only Baselines in Natural Language Inference; DOI 10.18653/v1/s18-2023; https://www.aclweb.org/anthology/S18-2023.pdf; poliak2018__b9cca75d0d.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 5, strona drukowana 184, sekcja: 5 Results
- **Cytat dowodowy:**

  > SNLI 69.17 33.82 +35.35 +104.52 69.00 34.28 +34.72 +101.28 78.2 89.3 MNLI-1 55.52 35.45 +20.07 +56.61 – 35.6 – – 72.3 80.60 MNLI-2 55.18 35.22 +19.96 +56.67

- **Kontrola cytatu:** match (strona PDF 5)
- **Ocena:** Liczby 69.00% oraz 34.28% w Tabeli 2 dla testu SNLI zgadzają się dokładnie.
- **Sugerowane działanie:** Pozostawić.

### F060 [PARTIALLY SUPPORTED] Gururangan i in. podają wynik ok. 67% (67.0%) dla modelu tylko na hipotezie o...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 100
- **Teza:** Gururangan i in. podają wynik ok. 67% (67.0%) dla modelu tylko na hipotezie oraz słowa zdradzające etykietę sleeping i nobody.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `gururangan2018`
- **Źródło:** Annotation Artifacts in Natural Language Inference Data; DOI 10.18653/v1/n18-2017; https://www.aclweb.org/anthology/N18-2017.pdf; gururangan2018__885a952055.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `PARTIALLY SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 2, strona drukowana 108, sekcja: 3 Evaluating Hypothesis-Only Baselines
- **Cytat dowodowy:**

  > majority class 34.3 [...] fastText 67.0 [...] Table 2: Performance of a premise-oblivious text classifier on NLI.

- **Kontrola cytatu:** match (strona PDF 2)
- **Ocena:** Praca Gururangan i in. potwierdza wynik 67,0% dla modelu tylko na hipotezie (Tabela 2). Jednak dokładne statystyki p(l|w)=0,88 przy 108 wystąpieniach dla 'sleeping' oraz 1,00 przy 52 dla 'nobody' pochodzą z tabeli 3 pracy Poliak i in. (2018), a nie z Gururangan i in. (którzy podają udziały 3,2% i 0,1%).
- **Sugerowane działanie:** Doprecyzować w tekście, że statystyki liczbowe p(l|w) i liczności dla słów sleeping i nobody pochodzą z pracy Poliak i in. (2018).

### F061 [SUPPORTED] Korelacja słów dotyczy BiLSTM z wektorami GloVe, a nie pretrenowanych transfo...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 100
- **Teza:** Korelacja słów dotyczy BiLSTM z wektorami GloVe, a nie pretrenowanych transformerów.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `poliak2018`
- **Źródło:** Hypothesis Only Baselines in Natural Language Inference; DOI 10.18653/v1/s18-2023; https://www.aclweb.org/anthology/S18-2023.pdf; poliak2018__b9cca75d0d.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 2, strona drukowana 181, sekcja: 3 Method
- **Cytat dowodowy:**

  > we map the resulting to- kens to 300-dimensional GloVe vectors (Penning- ton et al., 2014) trained on 840 billion tokens from the Common Crawl, using the GloVe OOV vec- tor for unknown words. We opti

- **Kontrola cytatu:** match (strona PDF 2)
- **Ocena:** Potwierdzone: architektura modeli opierała się na wektorach GloVe i enkoderze BiLSTM.
- **Sugerowane działanie:** Pozostawić.

### F062 [SUPPORTED] Pełny model InferSent przewiduje sprzeczność dla hipotez ze słowem sleeping w...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 100
- **Teza:** Pełny model InferSent przewiduje sprzeczność dla hipotez ze słowem sleeping w 0.24 przypadków, przy empirycznym p(l|w)=0.88 i liczności 108.
- **Rodzaj tezy:** numeric_result
- **Klucz cytowania:** `belinkov2019`
- **Źródło:** On Adversarial Removal of Hypothesis-only Bias in Natural Language Inference; DOI 10.18653/v1/s19-1028; https://www.aclweb.org/anthology/S19-1028.pdf; belinkov2019__35c800ff19.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 5, strona drukowana 260, sekcja: 4 Experiments and Results
- **Cytat dowodowy:**

  > Word Count ˆp(l|w) Baseline AdvCls (1,1) AdvDat (0.4,1) AdvDat (1,1) sleeping 108 0.88 0.24 15.63 53.13 -81.25

- **Kontrola cytatu:** match (strona PDF 5)
- **Ocena:** Dokładne potwierdzenie liczb w Tabeli 3: sleeping, count 108, p(l|w)=0.88, baseline przewiduje sprzeczność w 0.24 (24%).
- **Sugerowane działanie:** Pozostawić.

### F063 [SUPPORTED] Bastings i in. badają protokołem czy metody salience ujawniają skróty.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 102
- **Teza:** Bastings i in. badają protokołem czy metody salience ujawniają skróty.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `bastings2022`
- **Źródło:** ``Will You Find These Shortcuts?'' A Protocol for Evaluating the Faithfulness of Input Salience Methods for Text Classification; https://arxiv.org/pdf/2111.07367.pdf; bastings2022__ac8902bfb4.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > A Protocol for Evaluating the Faithfulness of Input Salience Methods for Text Classification [...] we do an in-depth analysis of four standard salience method classes on a range of datasets and lexical shortcuts

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: protokół badania wykrywania skrótów przez metody salience.
- **Sugerowane działanie:** Pozostawić.

### F064 [SUPPORTED] Thorne i in.: w 60% z 250 przejrzanych przykładów z SNLI fraza podmiotowa jes...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 104
- **Teza:** Thorne i in.: w 60% z 250 przejrzanych przykładów z SNLI fraza podmiotowa jest wspólna dla przesłanki i hipotezy.
- **Rodzaj tezy:** numeric_result
- **Klucz cytowania:** `thorne2019`
- **Źródło:** Generating Token-Level Explanations for Natural Language Inference; DOI 10.18653/v1/n19-1101; https://arxiv.org/pdf/1904.10717.pdf; thorne2019__eb467cf8a4.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 5, strona drukowana 5, sekcja: 5 Analysis
- **Cytat dowodowy:**

  > This is corroborated by a survey of 250 instances from the SNLI dataset, where we found that all or part of the subject noun phrase remained unchanged between the premise and hypothesis sentences 60% of the time.

- **Kontrola cytatu:** match (strona PDF 5)
- **Ocena:** Dosłowne potwierdzenie liczb 250 instancji i 60% w sekcji 5 pracy Thorne i in.
- **Sugerowane działanie:** Pozostawić.

### F065 [SUPPORTED] Madsen i in. opisują heurystyki znane z HANS (nakładanie się słów, podciąg, s...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 104
- **Teza:** Madsen i in. opisują heurystyki znane z HANS (nakładanie się słów, podciąg, składnik).
- **Rodzaj tezy:** background
- **Klucz cytowania:** `madsen2022`
- **Źródło:** Post-hoc Interpretability for Neural NLP: A Survey; DOI 10.1145/3546577; https://arxiv.org/pdf/2108.04840; madsen2022__195b849cc8.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 29, strona drukowana 183, sekcja: 12.3 Input Perturbation
- **Cytat dowodowy:**

  > McCoy et al. [74] hypothesise that models may not actually learn to understand the sentences but merely use heuristics to identify entailment. They propose 3 heuristics based on the linguistic properties: lexical overlap, subsequence, and constituent.

- **Kontrola cytatu:** match (strona PDF 29)
- **Ocena:** Potwierdzone omówienie 3 heurystyk HANS w przeglądzie Madsen i in.
- **Sugerowane działanie:** Pozostawić.

### F066 [SUPPORTED] Trzy heurystyki składniowe w HANS: lexical overlap, subsequence, constituent.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 104
- **Teza:** Trzy heurystyki składniowe w HANS: lexical overlap, subsequence, constituent.
- **Rodzaj tezy:** definition
- **Klucz cytowania:** `mccoy2019`
- **Źródło:** Right for the Wrong Reasons: Diagnosing Syntactic Heuristics in Natural Language Inference; DOI 10.18653/v1/p19-1334; https://www.aclweb.org/anthology/P19-1334.pdf; mccoy2019__cc53f46022.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 2, strona drukowana 3429, sekcja: 2 Syntactic Heuristics
- **Cytat dowodowy:**

  > We focus on three heuristics: the lexical overlap heuristic, the subsequence heuristic, and the constituent heuristic, all defined in Table 1.

- **Kontrola cytatu:** match (strona PDF 2)
- **Ocena:** Dokładne potwierdzenie 3 heurystyk w sekcji 2 i tabeli 1 pracy McCoy i in.
- **Sugerowane działanie:** Pozostawić.

### F067 [SUPPORTED] Atrybucje na poziomie słów nie opisują relacji woman -> person w parach NLI.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 104
- **Teza:** Atrybucje na poziomie słów nie opisują relacji woman -> person w parach NLI.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `camburu2018`
- **Źródło:** e-SNLI: Natural Language Inference with Natural Language Explanations; https://arxiv.org/pdf/1812.01193.pdf; camburu2018__bbfd15b4a1.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 5, strona drukowana 5, sekcja: 4.3 ExplainThenPredict: Generate an explanation then predict a label
- **Cytat dowodowy:**

  > For example, the explanation "A woman is a person" would be a correct explanation for the entailment pair ("A woman is in the park", "A person is in the park")

- **Kontrola cytatu:** match (strona PDF 5)
- **Ocena:** Potwierdzone: przykład relacji inferencyjnej między słowami.
- **Sugerowane działanie:** Pozostawić.

### F068 [SUPPORTED] Wyjaśnienia drugiego rzędu uwzględniające interakcje cech.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 104
- **Teza:** Wyjaśnienia drugiego rzędu uwzględniające interakcje cech.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `samek2021`
- **Źródło:** Explaining Deep Neural Networks and Beyond: A Review of Methods and Applications; DOI 10.1109/jproc.2021.3060483; https://arxiv.org/pdf/2003.07631; samek2021__07d6e3335f.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 11, strona drukowana 2483, sekcja: VI-B Explaining Beyond Deep Networks
- **Cytat dowodowy:**

  > at each step applying a second-order Taylor expansion, we arrive conceptually at an attribution of the similarity score y(x, x′) to pairs of input features.

- **Kontrola cytatu:** match (strona PDF 11)
- **Ocena:** Potwierdzone w sekcji VI-B dla atrybucji drugiego rzędu par cech wejściowych.
- **Sugerowane działanie:** Pozostawić.

### F069 [SUPPORTED] Ograniczenie metod atrybucji salience w reprezentowaniu skrótów.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 104
- **Teza:** Ograniczenie metod atrybucji salience w reprezentowaniu skrótów.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `bastings2022`
- **Źródło:** ``Will You Find These Shortcuts?'' A Protocol for Evaluating the Faithfulness of Input Salience Methods for Text Classification; https://arxiv.org/pdf/2111.07367.pdf; bastings2022__ac8902bfb4.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > A prominent class of explainability techniques as- sign salience scores to the input features, which reﬂect the importance of the features to the model’

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone w sekcji 1 i 2 pracy Bastings i in. (2022).
- **Sugerowane działanie:** Pozostawić.

### F070 [SUPPORTED] Thorne i in. uruchamiali LIME i Anchors osobno dla pojedynczych wejść.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 106
- **Teza:** Thorne i in. uruchamiali LIME i Anchors osobno dla pojedynczych wejść.
- **Rodzaj tezy:** method
- **Klucz cytowania:** `thorne2019`
- **Źródło:** Generating Token-Level Explanations for Natural Language Inference; DOI 10.18653/v1/n19-1101; https://arxiv.org/pdf/1904.10717.pdf; thorne2019__eb467cf8a4.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 3, strona drukowana 3, sekcja: 4 Explaining Predictions
- **Cytat dowodowy:**

  > niques for generating token-level expla- nations: LIME (Ribeiro et al., 2016) and Anchors (Ribeiro et al., 2018). Both techniques probe a classiﬁer by making perturbations to a single in- put and mode

- **Kontrola cytatu:** match (strona PDF 3)
- **Ocena:** Potwierdzone: badanie perturbacji pojedynczego wejścia.
- **Sugerowane działanie:** Pozostawić.

### F071 [SUPPORTED] W tabeli model nadzorowany ma F1=55.70 (przesłanka) i 65.41 (hipoteza), więce...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 106
- **Teza:** W tabeli model nadzorowany ma F1=55.70 (przesłanka) i 65.41 (hipoteza), więcej niż LIME (53.72 i 61.58).
- **Rodzaj tezy:** numeric_result
- **Klucz cytowania:** `thorne2019`
- **Źródło:** Generating Token-Level Explanations for Natural Language Inference; DOI 10.18653/v1/n19-1101; https://arxiv.org/pdf/1904.10717.pdf; thorne2019__eb467cf8a4.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 4, strona drukowana 4, sekcja: 4 Explaining Predictions
- **Cytat dowodowy:**

  > Fully Supervised LSTM-CRF 0.02 86.91 40.98 55.70 81.16 54.79 65.41 [...] LIME 64 60.56 48.28 53.72 57.04 66.92 61.58

- **Kontrola cytatu:** match (strona PDF 4)
- **Ocena:** Wszystkie 4 wartości F1 w Tabeli 1 zgadzają się dokładnie.
- **Sugerowane działanie:** Pozostawić.

### F072 [SUPPORTED] W ERASER LIME wypada najlepiej pod względem wierności, a prosty gradient niew...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 110
- **Teza:** W ERASER LIME wypada najlepiej pod względem wierności, a prosty gradient niewiele lepiej niż losowy ranking.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `deyoung2020`
- **Źródło:** ERASER: A Benchmark to Evaluate Rationalized NLP Models; DOI 10.18653/v1/2020.acl-main.408; https://www.aclweb.org/anthology/2020.acl-main.408.pdf; deyoung2020__7f721017a6.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 8, strona drukowana 4450, sekcja: 5 Benchmark Experiments
- **Cytat dowodowy:**

  > To soft score features we consider: Simple gradients, attention induced over contextualized representations, and LIME [...] GloVe + LSTM - Gradient [...] GloVe + LSTM - Lime [...] GloVe + LSTM - Random

- **Kontrola cytatu:** match (strona PDF 8)
- **Ocena:** Potwierdzone wynikami Tabeli 3 i dyskusją na stronach 8-9.
- **Sugerowane działanie:** Pozostawić.

### F073 [SUPPORTED] Atanasova i in. stwierdzają, że metody gradientowe z agregacją L2 wypadają na...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 110
- **Teza:** Atanasova i in. stwierdzają, że metody gradientowe z agregacją L2 wypadają najlepiej, a LIME ma najlepsze wyniki w dwóch przypadkach.
- **Rodzaj tezy:** comparison
- **Klucz cytowania:** `atanasova2020`
- **Źródło:** A Diagnostic Study of Explainability Techniques for Text Classification; DOI 10.18653/v1/2020.emnlp-main.263; https://www.aclweb.org/anthology/2020.emnlp-main.263.pdf; atanasova2020__9c9e38ab89.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 7, strona drukowana 3262, sekcja: 5 Results
- **Cytat dowodowy:**

  > From the non-gradient based explain- ability methods, LIME has the best performance, where in two out of nine cases it has the best perfor- mance.

- **Kontrola cytatu:** match (strona PDF 7)
- **Ocena:** Dosłowne potwierdzenie w sekcji 5: LIME najlepszy w 2 z 9 przypadków.
- **Sugerowane działanie:** Pozostawić.

### F074 [SUPPORTED] Mersha i in. zostawiają jako kierunek dalszych badań transformery, Integrated...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 110
- **Teza:** Mersha i in. zostawiają jako kierunek dalszych badań transformery, Integrated Gradients i porównanie metod.
- **Rodzaj tezy:** background
- **Klucz cytowania:** `mersha2024`
- **Źródło:** Explainability in Neural Networks for Natural Language Processing Tasks; https://arxiv.org/pdf/2412.18036.pdf; mersha2024__4ea375cdff.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 7, strona drukowana 7, sekcja: 6 Future Work
- **Cytat dowodowy:**

  > arch. Future efforts will explore techniques like Integrated Gradients, Layer-wise Relevance Prop- agation (LRP), and Attention-based Explanations to analyze the decision-making process of these compl

- **Kontrola cytatu:** match (strona PDF 7)
- **Ocena:** Potwierdzone w sekcji 6 (Future Work) na stronie 7.
- **Sugerowane działanie:** Pozostawić.

### F075 [SUPPORTED] ERASER jako benchmark do ewaluacji modeli NLP z racjonalizacjami.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 122
- **Teza:** ERASER jako benchmark do ewaluacji modeli NLP z racjonalizacjami.
- **Rodzaj tezy:** background
- **Klucz cytowania:** `deyoung2020`
- **Źródło:** ERASER: A Benchmark to Evaluate Rationalized NLP Models; DOI 10.18653/v1/2020.acl-main.408; https://www.aclweb.org/anthology/2020.acl-main.408.pdf; deyoung2020__7f721017a6.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 4443, sekcja: Abstract
- **Cytat dowodowy:**

  > ERASER : A Benchmark to Evaluate Rationalized NLP Models Jay DeYoung⋆Ψ, Sarthak Jain⋆Ψ, Nazneen Fatema Rajani⋆Φ, Eric LehmanΨ, Caiming XiongΦ, Richard

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Zgodne z zakresem i opisem benchmarku ERASER.
- **Sugerowane działanie:** Pozostawić.

### F076 [SUPPORTED] Atanasova et al. badają właściwości diagnostyczne metod wyjaśnialności.

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 123
- **Teza:** Atanasova et al. badają właściwości diagnostyczne metod wyjaśnialności.
- **Rodzaj tezy:** background
- **Klucz cytowania:** `atanasova2020`
- **Źródło:** A Diagnostic Study of Explainability Techniques for Text Classification; DOI 10.18653/v1/2020.emnlp-main.263; https://www.aclweb.org/anthology/2020.emnlp-main.263.pdf; atanasova2020__9c9e38ab89.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 3256, sekcja: Abstract
- **Cytat dowodowy:**

  > In this paper, we develop a comprehensive list of diagnostic properties for evaluating existing explainability techniques. We then employ the proposed list to compare a set of diverse explainability t

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Zgodne z opisem badań porównawczych w pracy Atanasova i in.
- **Sugerowane działanie:** Pozostawić.

### F077 [SUPPORTED] Thorne et al.: badanie wyjaśnień na poziomie tokenów dla wnioskowania w język...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 124
- **Teza:** Thorne et al.: badanie wyjaśnień na poziomie tokenów dla wnioskowania w języku naturalnym (NLI).
- **Rodzaj tezy:** background
- **Klucz cytowania:** `thorne2019`
- **Źródło:** Generating Token-Level Explanations for Natural Language Inference; DOI 10.18653/v1/n19-1101; https://arxiv.org/pdf/1904.10717.pdf; thorne2019__eb467cf8a4.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: Abstract
- **Cytat dowodowy:**

  > dataset (Camburu et al., 2018). Annotators were provided a premise and hypothesis and asked to highlight words considered essential

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Zgodne z opisem konfiguracji w pracy Thorne i in.
- **Sugerowane działanie:** Pozostawić.

### F078a [SUPPORTED] Artefakty hipotezy w SNLI są dokumentowane modelami tylko na hipotezie (Polia...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 130
- **Teza:** Artefakty hipotezy w SNLI są dokumentowane modelami tylko na hipotezie (Poliak et al. 2018).
- **Rodzaj tezy:** background
- **Klucz cytowania:** `poliak2018`
- **Źródło:** Hypothesis Only Baselines in Natural Language Inference; DOI 10.18653/v1/s18-2023; https://www.aclweb.org/anthology/S18-2023.pdf; poliak2018__b9cca75d0d.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 180, sekcja: Abstract
- **Cytat dowodowy:**

  > ther words, a baseline system with access only to hypotheses (Figure 1b) can be said to perform NLI only in the sense that it is un- derstanding language based on prior background knowledge. If this b

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: analiza modeli mających dostęp wyłącznie do hipotezy.
- **Sugerowane działanie:** Pozostawić.

### F078b [SUPPORTED] Artefakty hipotezy w SNLI są dokumentowane modelami tylko na hipotezie (Gurur...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 130
- **Teza:** Artefakty hipotezy w SNLI są dokumentowane modelami tylko na hipotezie (Gururangan et al. 2018).
- **Rodzaj tezy:** background
- **Klucz cytowania:** `gururangan2018`
- **Źródło:** Annotation Artifacts in Natural Language Inference Data; DOI 10.18653/v1/n18-2017; https://www.aclweb.org/anthology/N18-2017.pdf; gururangan2018__885a952055.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 107, sekcja: Abstract
- **Cytat dowodowy:**

  > Specifically, we show that a simple text categorization model can correctly classify the hypothesis alone in about 67% of SNLI

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: wykazanie artefaktów za pomocą klasyfikatora hipotezy (fastText).
- **Sugerowane działanie:** Pozostawić.

### F079 [SUPPORTED] Ocena tego, czy metody salience ujawniają skróty, opiera się na skrótach wstr...

- **Miejsce w manuskrypcie:** `sections/stan_wiedzy.tex`, linia 130
- **Teza:** Ocena tego, czy metody salience ujawniają skróty, opiera się na skrótach wstrzykniętych do zadań z jednym tekstem (Bastings et al. 2022).
- **Rodzaj tezy:** method
- **Klucz cytowania:** `bastings2022`
- **Źródło:** ``Will You Find These Shortcuts?'' A Protocol for Evaluating the Faithfulness of Input Salience Methods for Text Classification; https://arxiv.org/pdf/2111.07367.pdf; bastings2022__ac8902bfb4.pdf
- **Poziom dostępu:** pełny tekst (PDF)
- **Status:** `SUPPORTED`
- **Lokalizacja dowodu:** strona PDF 1, strona drukowana 1, sekcja: 1 Introduction
- **Cytat dowodowy:**

  > A Protocol for Evaluating the Faithfulness of Input Salience Methods for Text Classification [...] we do an in-depth analysis of four standard salience method classes on a range of datasets and lexical shortcuts

- **Kontrola cytatu:** match (strona PDF 1)
- **Ocena:** Potwierdzone: protokół oceny wierności ze skrótami syntetycznymi na klasyfikacji tekstu.
- **Sugerowane działanie:** Pozostawić.

## Źródła

| Klucz | Tytuł | Poziom dostępu | Wersja | Licencja | Pochodzenie | URL | Pobrano (UTC) | SHA-256 |
|---|---|---|---|---|---|---|---|---|
| abnar2020 | Quantifying Attention Flow in Transformers | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://www.aclweb.org/anthology/2020.acl-main.385.pdf | 2026-10-11T19:47:34Z | d42ff6344ffb |
| atanasova2020 | A Diagnostic Study of Explainability Techniques for Text Classifica... | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://www.aclweb.org/anthology/2020.emnlp-main.263.pdf | 2026-10-11T19:47:37Z | 7083fdbce092 |
| bastings2020 | The elephant in the interpretability room: Why use attention as exp... | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/2010.05607.pdf | 2026-10-11T19:47:38Z | 762852369f71 |
| bastings2022 | ``Will You Find These Shortcuts?'' A Protocol for Evaluating the Fa... | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/2111.07367.pdf | 2026-10-11T19:47:41Z | 99fd3909b0b1 |
| belinkov2019 | On Adversarial Removal of Hypothesis-only Bias in Natural Language... | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://www.aclweb.org/anthology/S19-1028.pdf | 2026-10-11T19:47:42Z | 4bd19f5e19ed |
| bowman2015 | A large annotated corpus for learning natural language inference | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://aclanthology.org/D15-1075.pdf | 2026-10-11T19:47:44Z | 7c57361a3046 |
| calderon2025 | On Behalf of the Stakeholders: Trends in NLP Model Interpretability... | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://aclanthology.org/2025.naacl-long.29.pdf | 2026-10-11T19:47:44Z | 63c5cc5ac67c |
| camburu2018 | e-SNLI: Natural Language Inference with Natural Language Explanations | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1812.01193.pdf | 2026-10-11T19:47:45Z | ce704223529f |
| chefer2021 | Generic Attention-model Explainability for Interpreting Bi-Modal an... | pełny tekst (PDF) | submittedVersion | cc-by | open-access download | https://arxiv.org/pdf/2103.15679 | 2026-10-11T19:47:55Z | a445473e7acc |
| devlin2019 | BERT: Pre-training of Deep Bidirectional Transformers for Language... | pełny tekst (PDF) |  |  | user-provided (manual/) |  | 2026-10-11T19:50:37Z | 987545ffb087 |
| deyoung2020 | ERASER: A Benchmark to Evaluate Rationalized NLP Models | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://www.aclweb.org/anthology/2020.acl-main.408.pdf | 2026-10-11T19:47:57Z | 1fe914b02b96 |
| enguehard2023 | Sequential Integrated Gradients: a simple but effective method for... | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://aclanthology.org/2023.findings-acl.477.pdf | 2026-10-11T19:47:58Z | 559726c8228f |
| gururangan2018 | Annotation Artifacts in Natural Language Inference Data | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://www.aclweb.org/anthology/N18-2017.pdf | 2026-10-11T19:47:59Z | a165cbab4147 |
| hooker2019 | A Benchmark for Interpretability Methods in Deep Neural Networks | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1806.10758 | 2026-10-11T19:48:02Z | 8e735036f4a7 |
| jacovi2020 | Towards Faithfully Interpretable NLP Systems: How Should We Define... | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://www.aclweb.org/anthology/2020.acl-main.386.pdf | 2026-10-11T19:48:03Z | 7094bfe9b845 |
| jain2019 | Attention is not Explanation | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1902.10186.pdf | 2026-10-11T19:48:05Z | ffc666e7e27d |
| kokhlikyan2020 | Captum: A unified and generic model interpretability library for Py... | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/2009.07896.pdf | 2026-10-11T19:48:08Z | 0b326a5c44b7 |
| li2016 | Understanding Neural Networks through Representation Erasure | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1612.08220.pdf | 2026-10-11T19:48:11Z | d78cea49dca9 |
| lundberg2017 | A Unified Approach to Interpreting Model Predictions | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1705.07874 | 2026-10-11T19:48:14Z | 01c7aa8f7d9e |
| madsen2022 | Post-hoc Interpretability for Neural NLP: A Survey | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/2108.04840 | 2026-10-11T19:48:17Z | 8931a3df9f3a |
| mccoy2019 | Right for the Wrong Reasons: Diagnosing Syntactic Heuristics in Nat... | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://www.aclweb.org/anthology/P19-1334.pdf | 2026-10-11T19:48:18Z | c9c106161f40 |
| mersha2024 | Explainability in Neural Networks for Natural Language Processing T... | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/2412.18036.pdf | 2026-10-11T19:48:19Z | 401cf8bae085 |
| poliak2018 | Hypothesis Only Baselines in Natural Language Inference | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://www.aclweb.org/anthology/S18-2023.pdf | 2026-10-11T19:48:20Z | b8a51ad44105 |
| ribeiro2016 | ``Why Should I Trust You?'': Explaining the Predictions of Any Clas... | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1602.04938.pdf | 2026-10-11T19:48:24Z | 365079753571 |
| saleem2022 | Explaining deep neural networks: A survey on the global interpretat... | niedostępne |  |  | DOWNLOAD_FAILED | https://doi.org/10.1016/j.neucom.2022.09.129 |  |  |
| samek2021 | Explaining Deep Neural Networks and Beyond: A Review of Methods and... | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/2003.07631 | 2026-10-11T19:48:32Z | 7044caf363dd |
| sanh2019 | DistilBERT, a distilled version of BERT: smaller, faster, cheaper a... | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1910.01108.pdf | 2026-10-11T19:48:33Z | a70c78e2b4db |
| serrano2019 | Is Attention Interpretable? | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://www.aclweb.org/anthology/P19-1282.pdf | 2026-10-11T19:48:37Z | db94f64d4708 |
| shapdocs | SHAP documentation | niedostępne |  |  | NO_OPEN_ACCESS_PDF_FOUND |  |  |  |
| shrikumar2016 | Not Just a Black Box: Learning Important Features Through Propagati... | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1605.01713.pdf | 2026-10-11T19:48:42Z | b3c12d808850 |
| simonyan2013 | Deep Inside Convolutional Networks: Visualising Image Classificatio... | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1312.6034 | 2026-10-11T19:48:44Z | fa812c1af4df |
| slack2020 | Fooling LIME and SHAP: Adversarial Attacks on Post hoc Explanation... | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1911.02508 | 2026-10-11T19:48:47Z | 8b007cf45f00 |
| socher2013 | Recursive Deep Models for Semantic Compositionality Over a Sentimen... | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://aclanthology.org/D13-1170.pdf | 2026-10-11T19:48:50Z | c08f19ffc32b |
| sundararajan2017 | Axiomatic Attribution for Deep Networks | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1703.01365 | 2026-10-11T19:48:53Z | f7ebd6fea293 |
| thorne2019 | Generating Token-Level Explanations for Natural Language Inference | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1904.10717.pdf | 2026-10-11T19:48:54Z | 9732c4f81041 |
| vashishth2019 | Attention Interpretability Across NLP Tasks | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1909.11218 | 2026-10-11T19:48:58Z | bc39a5c3bdc0 |
| wiegreffe2019 | Attention is not not Explanation | pełny tekst (PDF) | publishedVersion | cc-by | open-access download | https://www.aclweb.org/anthology/D19-1002.pdf | 2026-10-11T19:49:44Z | 874e427b9a56 |
| wolf2019 | HuggingFace's Transformers: State-of-the-art Natural Language Proce... | pełny tekst (PDF) | submittedVersion |  | open-access download | https://arxiv.org/pdf/1910.03771.pdf | 2026-10-11T19:49:47Z | 2768a7f33f19 |

## Pokrycie i ograniczenia

- Ustalenia (pary teza x źródło): 91
- Ustalenia z dowodem w pełnym tekście: 87
- Ustalenia ograniczone do abstraktu lub metadanych: 0
- Źródła niedostępne: saleem2022, shapdocs
- Strony ze słabą ekstrakcją tekstu: Brak.
- Cytowane źródła bez żadnego ustalenia: Brak.
- Cytowania bez pozycji audytu: 0
