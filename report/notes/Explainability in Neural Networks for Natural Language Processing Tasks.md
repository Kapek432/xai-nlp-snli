# [Mersha i in., 2024] Explainability in Neural Networks for Natural Language Processing Tasks

**Link:** https://arxiv.org/abs/2412.18036 (PDF: https://arxiv.org/pdf/2412.18036) **Data czytania:** 2026-10-09 **Status:** przeczytany dokładnie **Grupa tematyczna:** metoda (LIME), po części przegląd

---

## Problem i teza

Autorzy chcą pokazać, że LIME nadaje się do wyjaśniania sieci neuronowej klasyfikującej tekst, bo daje wyjaśnienia lokalne na poziomie pojedynczych słów. Jednocześnie przyznają, że LIME nie ujmuje zachowania globalnego ani interakcji między cechami. To raczej krótki raport z zastosowania jednej metody niż praca z nową tezą: wnioski są ogólne i nie opierają się na pomiarach.

## Metoda

- **Wyjaśniana sieć:** MLP trenowany na uśrednionych embeddingach Word2Vec dokumentu (preprocessing: lowercase, stopwordy, lematyzacja, usunięcie nagłówków i podpisów, filtrowanie długości; hiperparametry z grid search).
- **Wyjaśnianie:** LIME dla tekstu. Z oryginalnego dokumentu generuje się warianty z losowo usuniętymi słowami (reprezentacja binarna: słowo jest albo go nie ma), model czarnej skrzynki przypisuje im prawdopodobieństwa, a następnie dopasowuje się ważony (odległością od oryginału) model liniowy. Jego wagi to ważności słów.
- Jedyny parametr, który autorzy komentują, to liczba cech w wyjaśnieniu (6 w eksperymencie 1, 7 w eksperymencie 2, dobrane „zależnie od długości tekstu").
- Sekcja 2 zawiera krótką taksonomię metod: model-agnostic (LIME, SHAP, analiza perturbacji), model-specific (Integrated Gradients, attention) i example-based (przykłady kontrfaktyczne, funkcje wpływu, adversarial).

## Dane i konfiguracja eksperymentów

- **Zbiór:** 20 Newsgroups (20 kategorii, ok. 20 tys. dokumentów), podział 80/20 (16 tys. / 4 tys.).
- **Model:** MLP na uśrednionym Word2Vec.
- **Metryki klasyfikacji:** wymieniono accuracy, precision, recall, F1, ale w tekście nie podano żadnych wartości.
- **Eksperymenty z wyjaśnieniami:** dwa pojedyncze dokumenty (indeks 20 i 10), klasy christian / atheism. Brak jakiejkolwiek oceny ilościowej jakości wyjaśnień.

## Wyniki i wnioski

- Eksperyment 1 (dokument 20, prawdziwa klasa christian, prawdopodobieństwo ok. 0,58): wśród najważniejszych słów są „temple", „astro", „ocis", a z ujemnymi wagami „Newsreader", „PL8", „TIN". To w dużej mierze słowa z nagłówków i stopek postów, a nie z treści.
- Eksperyment 2 (dokument 10, prawdopodobieństwo 0,88): najwyższe wagi mają „rutgers", „athos" i „Christ", ujemne „article", „In", „writes". Autorzy zauważają, że „rutgers" (nazwa uczelni) nie ma sensu jako przesłanka za klasą Christian i tłumaczą to częstością słowa w danej klasie oraz tym, że reprezentacja słownikowa ignoruje strukturę i pozycję.
- Wniosek ogólny: LIME pokazuje, **które** słowa wpływają na wynik, ale nie wyjaśnia, **dlaczego** akurat te słowa są ważne. Autorzy sami zaznaczają, że analiza nie jest ostateczna.

## Ograniczenia

- **Brak ewaluacji wyjaśnień:** dwa przykłady, ocenione „na oko". Żadnej wierności (comprehensiveness / sufficiency), stabilności ani porównania z innymi metodami, mimo że sekcja 2 wymienia SHAP i IG.
- **Niespójność między modelem a wyjaśnieniem:** wyjaśniany model używa uśrednionych embeddingów Word2Vec, a autorzy tłumaczą wyniki „częstością słów w klasie" i przywołują Bag-of-Words, co nie pasuje do tej architektury. Wyjaśnienie dotyczy więc reprezentacji interpretowalnej LIME, nie faktycznych cech modelu.
- **Artefakty zbioru:** najważniejsze słowa (nagłówki, nazwy hostów, stopki) wskazują, że model uczy się metadanych, mimo deklarowanego usuwania nagłówków. W tekście wciąż widać nagłówki (Figure 7). To znany problem 20 Newsgroups, o którym pisze też oryginalna praca o LIME.
- **Drobne niedociągnięcia:** opis metodologii miesza tekst z danymi tabelarycznymi, prawdopodobieństwa w tekście nie zgadzają się dokładnie (0,42 / 0,58 vs 0,576), kilka podpisów rysunków ma ten sam numer. Dane autorzy wymieniają bez własnych liczb.
- **Status źródła:** preprint arXiv, brak widocznej recenzji. Do cytowania jako źródło merytoryczne słabe. Lepiej sięgać po oryginały (Ribeiro i in. 2016, Lipton 2018, Belinkov i in. 2020).
- Brak sprawdzenia: LIME na transformerach, zadania par zdań (NLI), wpływ liczby próbek i losowości LIME na wynik.

## Związek z naszym projektem

- [ ] bierzemy metodę
- [ ] bierzemy metrykę
- [ ] bierzemy zbiór danych / model
- [x] argument do dyskusji
- [x] tło do sekcji stanu wiedzy

Konkretnie:

- **Tło:** zwięzła taksonomia (model-agnostic / model-specific / example-based) i opis działania LIME dla tekstu mogą posłużyć jako punkt wyjścia do sekcji „stan wiedzy". Cytować raczej ostrożnie albo razem z Ribeiro i in. 2016.
- **Argument do dyskusji:** praca dobrze uzasadnia, po co nam metryki wierności. Wyjaśnienia LIME wyglądają wiarygodnie, a mogą wskazywać na artefakty zbioru („rutgers", nagłówki), więc samo oglądanie podświetleń nie wystarcza. Kierunek, który autorzy zostawiają jako „future work" (transformery, Integrated Gradients, porównanie metod), to dokładnie to, co robi nasz projekt, tylko z ilościową oceną.
- **Przestroga do projektu:** wyjaśniać trzeba model i reprezentację, którą faktycznie wykorzystuje. Przy naszym wspólnym interfejsie (`predict_proba` + agregacja do poziomu słów) warto jawnie opisać, co to znaczy „słowo" dla każdego modelu.
- Metody, zbioru ani modelu stąd nie bierzemy.

## Cytaty (krótkie, ze stron)

- "Unfortunately, LIME does not answer these questions." (sekcja 5.2, po eksperymencie 2; numer strony do uzupełnienia z PDF)

## Pytania i wątpliwości

- Czy wyjaśnienia dla „rutgers" itp. są artefaktem zbioru, czy mylącym zachowaniem LIME dla modelu na Word2Vec? Praca tego nie rozstrzyga.
- Jak stabilne są te wyjaśnienia między uruchomieniami LIME (losowe perturbacje)? Autorzy nie podają. Warto to uwzględnić w naszej analizie stabilności.
- Do przeczytania w następnej kolejności: Ribeiro i in. 2016 (oryginał LIME), Lipton 2018 (czym jest interpretowalność), Belinkov i in. 2020 (przegląd interpretowalności w NLP), Doshi-Velez i Kim 2017 (ewaluacja interpretowalności), Gholizadeh i Zhou 2021 (wyjaśnialność w głębokim NLP).