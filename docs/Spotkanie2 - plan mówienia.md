# Spotkanie 2 — plan mówienia EN/PL

Numeracja slajdów i kolejność odpowiadają [outline](Spotkanie2%20-%20outline.md).

## Cel i literatura

Przedstawiamy jeden projekt: porównanie lokalnych metod XAI dla sentymentu i NLI w EN oraz PL. Cztery pytania dotyczą wierności, poprawności implementacji, zależności od hipotezy i powtarzalności obserwacji w polskich zadaniach. Różnice domen, klas i modeli nie pozwalają przypisać różnic wyników samemu językowi.

Przy literaturze wyjaśniamy różnicę między wiernością modelowi a wiarygodnością dla człowieka. Comprehensiveness i sufficiency są testami względem modelu; usuwanie i maskowanie zmieniają rozkład wejść. Dlatego potrzebujemy obu strategii, punktów odniesienia, testów poprawności i kontroli interwencyjnej dla NLI.

## Dane EN/PL

Pokazujemy SST-2 i PolEmo razem jako sentyment, potem SNLI i CDSC-E jako NLI. Polskie fragmenty są prawdziwymi przykładami train; w PolEmo etykieta dotyczy całego dokumentu, nie tylko pokazanego fragmentu. Dla CDSC-E trzymamy kierunek B → A: B jest przesłanką, A hipotezą.

Po przykładach pokazujemy podziały i rozkłady klas obu języków. PolEmo: 5783/723/722, cztery klasy; CDSC-E: 8000/1000/1000, neutral stanowi 74,4% testu. Rozłączność identycznych tekstów/par nie dowodzi niezależności wszystkich zdań lub obrazów źródłowych. e-SNLI dostarcza highlights tylko dla EN.

## TF-IDF i analiza cech

EN: SST-2 accuracy 82,22%; SNLI para 62,02%, tylko hipoteza 62,66%. PL: PolEmo accuracy 82,69%, macro-F1 0,786; CDSC-E para 76,00%, 0,519, tylko hipoteza 75,20%, 0,441. Dla CDSC-E zawsze przywołujemy majority 74,40%, macro-F1 0,284.

Wagi cech są diagnostyką modelu liniowego. Dla PolEmo pokazujemy wszystkie cztery klasy; dla CDSC-E cechy modelu hipotezy i udział wag obu segmentów. Czerwony oznacza współczynnik przeciwny klasie, zielony wspierający. Są to współczynniki LR, a nie atrybucje każdego konkretnego wystąpienia słowa. Duży udział hipotezy w wagach nie dowodzi pomijania P przy konkretnej predykcji.

## BiLSTM

Wspólna architektura scratch; NLI A skleja P i H separatorem. EN po tuningu ma embedding 200, hidden 256, dropout 0,5. PL: embedding 100, hidden 128, dropout 0,3, batch 48; wybór checkpointu przez macro-F1 na val. PolEmo limit 256 i epoka 10/12, CDSC-E limit 128 i epoka 7/10.

PL test: PolEmo 77,42% accuracy i 0,758 macro-F1; CDSC-E 75,70% i 0,604. Obcięto 6,93% opinii testowych PolEmo, żadnej pary CDSC-E. Metryki testowe odtworzono z checkpointów na CPU. Testy syntetyczne nie są wynikami badawczymi.

## Porównanie i błędy

TF-IDF przewyższa BiLSTM na obu zadaniach sentymentu. CDSC-E: BiLSTM poprawia macro-F1 o 0,085, mimo accuracy niższej o 0,3 p.p. PolEmo: duża luka train–val, trudna klasa ambiguous (F1 BiLSTM 0,473). CDSC-E: recall entailment tylko 17,89%; macierz pokazuje częste przejście do neutral.

To pojedynczy seed 42, bez rozstrzygnięcia istotności. Nie wybieramy konfiguracji na podstawie testu. Odróżniamy obserwację silnego baseline'u H od dowodu ignorowania P, który wymaga interwencji.

## Aplikacja i kolejne etapy

Wyniki filtrujemy po języku i datasecie; galeria obejmuje analizę danego datasetu, a wykresy statyczne wskazują zapisane przebiegi. Mapa postępu obejmuje EN/PL, zbiory, HerBERT i warianty embeddingów/A–B. Przewidziana funkcja pozostaje zablokowana aż do implementacji.

Kolejne etapy: GloVe EN, fastText EN/PL, bi-encoder B dla NLI, DistilBERT i HerBERT, IG własne/Captum, LIME, SHAP i rollout, pełne eksperymenty oraz wszystkie cztery osie ablacji. Próby XAI do 1000 i 250 dla wolnych metod, treningi i pełna ewaluacja na 42/43/44, metody losowe na 101/102/103. Obecne pilotaże PL 200/50 zachowujemy; nie pokazujemy przyszłych eksperymentów jako wykonanych. Harmonogram prezentujemy etapami, bez dat.
