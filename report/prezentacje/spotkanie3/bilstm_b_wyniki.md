# BiLSTM B - figury i notatki do omówienia

Moduł wyników do docelowej prezentacji na spotkanie 3. Źródło: diagnostyczna próba val SNLI/CDSC-E, pięć wariantów B i seedy treningu 42/43/44. Pokazane metryki opisują zachowanie tych checkpointów na tej celowej próbie; nie wyznaczają przewagi języka ani populacyjnego rankingu metod.

[Trzy główne figury w PDF](figures/bilstm-methods-9554969945a38ad4/bilstm_b_meeting_figures.pdf). Pełny aneks PNG/PDF: [archiwum](../../../results/large/bilstm-methods-9554969945a38ad4_figures.zip). Dane i pochodzenie: [manifest figur](figures/bilstm-methods-9554969945a38ad4/manifest.json) oraz results/bilstm_method_figures_verification.json w katalogu projektu.

## 1. Pokrycie przed wynikami

![Pokrycie numeryczne IG](figures/bilstm-methods-9554969945a38ad4/coverage.png)

Do powiedzenia: „Zakończyliśmy 90 prób diagnostycznych IG. W 81 przypadkach spełniliśmy zamrożone kryteria, w pięciu wyczerpaliśmy rozdzielczość, a w czterech limit czasu. Każda referencja ma pełne 90 wejść. Na wykresach porównawczych każda metoda używa tych samych wejść dostępnych dla IG w danym modelu, więc n wynosi od 3 do 6. Braki pozostają widoczne.”

## 2. Delete: random i perturbacyjne punkty odniesienia

![Wspólna próba EN i PL - delete](figures/bilstm-methods-9554969945a38ad4/overview-delete.png)

Do powiedzenia: „Tutaj pokazuję fastText, seed treningu 42 oraz seed 101 metod losowych, po sześć wspólnych wejść na język. Większa comp oznacza większy spadek prawdopodobieństwa po usunięciu wybranych słów; mniejsza suff oznacza mniejszą stratę po zachowaniu tylko tych słów. IG wypada korzystniej od random/101 przy ilustracyjnym k=20%, lecz zestawienie z occlusion zależy od metryki i modelu.”

Dokładne wartości do odpowiedzi na pytanie, k=20%, delete, różnica IG minus random/101 w punktach procentowych: SNLI Δcomp=+35,41, Δsuff=-11,40; CDSC-E Δcomp=+33,60, Δsuff=-16,89. Obie średnie są liczone osobno na sześciu wspólnych wejściach danego checkpointu.

## 3. Mask: wrażliwość na sposób perturbacji

![Wspólna próba EN i PL - mask](figures/bilstm-methods-9554969945a38ad4/overview-mask.png)

Do powiedzenia: „Przy maskowaniu zastępujemy słowa natywnym `<unk>`, zachowując tę samą klasę i ranking atrybucji. To inna interwencja niż usuwanie, więc wartości i kolejność metod mogą się zmieniać. Ujemna suff oznacza, że po zachowaniu wybranej części wejścia model przypisał targetowi większe prawdopodobieństwo niż na pełnym wejściu; takich wyników nie zerujemy.”

Przykład tej wrażliwości przy k=20%: dla CDSC-E B/fastText/42 średnia różnica comp IG minus occlusion/delete wynosi -12,75 pp przy ewaluacji delete oraz +3,21 pp przy ewaluacji mask. Chodzi o tę samą metodę wyjaśniającą occlusion/delete i zmianę perturbacji używanej do pomiaru metryki.

## Aneks i granice interpretacji

- Główne figury są ilustracją: fastText, train42 i method101. Pełny aneks ma 10 figur krzywych i 10 figur sparowanych różnic dla wszystkich pięciu wariantów, trzech seedów treningu i trzech seedów metod losowych.

- W figurach paired k=20% kropka odpowiada jednemu wspólnemu wejściu, a romb średniej. Rozrzut wejść pokazujemy bez CI populacyjnego, ponieważ jest to mała, celowo dobrana próba val. Nie uśredniamy seedów.

- Occlusion/delete i occlusion/mask są dwoma sposobami generowania wyjaśnienia. Delete lub mask w tytule figury oznacza sposób ewaluacji comp/suff; LIME i SHAP w tej konfiguracji wyjaśniają przez delete.

- Wnioski dotyczą wierności zachowaniu modelu przy tych perturbacjach, nie zgodności z ludzką racjonalizacją. EN i PL różnią się danymi i checkpointami, więc same dwa panele nie identyfikują wpływu języka.

- Pełne próby testowe, pozostałe rodziny modeli, materiały demo i pozostały odbiór P4/P5 pozostają w zakresie projektu.
