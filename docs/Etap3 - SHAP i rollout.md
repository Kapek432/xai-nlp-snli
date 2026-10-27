# Etap 3 - SHAP i attention rollout

Obie metody zwracają wspólne Explanation z oryginalnymi offsetami Unicode, segmentami i widocznymi wystąpieniami słów. Są dostępne w runnerze i comp/suff. Paczka wejściowa bieżących treningów Colaba pozostaje zamrożona w wersji źródeł odpowiadającej 61c4eb3; metody uruchamiamy z bieżącego repozytorium po odebraniu i zweryfikowaniu checkpointów.

## SHAP: zdefiniowana gra i budżet

Implementacja explain/shap_expl.py używa bibliotecznego PermutationExplainer z maskerem Independent i jednym zerowym tłem. Dane biblioteki to binarne cechy poszczególnych widocznych wystąpień słów; adapter gry rekonstruuje natywny tekst albo parę P/H. Nie używamy automatycznego text maskera ani grupowania słów w drzewo Partition. Każde powtórzenie i segment są oddzielną cechą. Wartość koalicji to prawdopodobieństwo jednej stałej klasy, domyślnie oryginalnej predykcji; link identity pozostawia skalę probability.

Nieobecne wystąpienie jest usuwane albo zastępowane jawnym markerem. Zachowujemy pozostałe fragmenty źródła i widoczne znaczniki strukturalne, odcinamy pierwotnie ukryty sufiks. Pełna koalicja korzysta z oryginalnej predykcji na niezmienionym wejściu. Base value to prawdopodobieństwo po usunięciu/zamaskowaniu wszystkich widocznych słów. To zdefiniowana interwencyjna gra perturbacji tekstowych; nie estymuje warunkowego rozkładu języka, a teksty koalicji mogą być OOD.

Dla n widocznych cech wymagamy max_evals >= 2*n+1, bez cichego zwiększania budżetu. Biblioteka wykonuje floor(max_evals/(2*n+1)) pełnych cykli, każdy z przejściem do przodu i wstecz; niewykorzystana reszta budżetu nie tworzy kolejnego cyklu. Domyślne 200 wystarcza najwyżej dla 99 cech. Dla 100 wymagane jest minimum 201; dłuższe opinie wymagają większego jawnego budżetu. Przekroczenie limitu kończy przykład czytelnym błędem, pozostawiając wcześniejszy postęp joba. W pilotażu należy ustalić budżet według długości i kosztu, bez strojenia jakości na teście.

Metadane zapisują wariant algorytmu/maskera/linku, seed i derived_seed, max_evals, minimum_evals, num_features, permutation_cycles, coalition_evaluation_slots, strategię, marker, batch, base_value, original_target_probability, attribution_sum, additivity_residual, unique_model_queries, pokrycie i czas. Rzeczywiste zapytania współdzielą cache identycznych tekstów i ograniczony batch; liczba slotów algorytmu nie oznacza tylu różnych wywołań sieci. Pusty zestaw cech daje puste wyjaśnienie, base równy oryginalnej probability i zero cykli.

Signed wartości pozostają w oryginalnej skali. Kontrola base + suma ≈ probability weryfikuje addytywność wyniku gry; mały residual nie dowodzi dokładności pojedynczych wartości Shapleya. Mały budżet nadal daje aproksymację, zwłaszcza dla interakcji wyższego rzędu.

Runner wymaga osobnego seedu 101/102/103. Dla każdego wejścia seed jest wyprowadzany z SHA256(method, seed, task, input), więc kolejność przykładów i batchowanie predykcji nie zmieniają permutacji. Obecna biblioteka używa globalnego NumPy RNG: nasze wywołania są serializowane RLock, a stan jest przywracany także po błędzie. Nie zapewnia to izolacji obcych wątków korzystających równolegle z globalnego np.random; runner jest sekwencyjny, a ewentualna przyszła równoległość powinna używać osobnych procesów.

API i minimalny budżet zweryfikowano przez Context7 oraz źródło zainstalowanego SHAP 0.53.0: [PermutationExplainer](https://github.com/shap/shap/blob/main/shap/explainers/_permutation.py). Zależności i lockfile nie zostały zmienione.

## Attention rollout: propagacja od CLS

Implementacja explain/attention.py pobiera rzeczywiste eager attention z istniejącego adaptera TransformerPredictProba. Dla każdej warstwy w kolejności od dolnej do górnej średniuje głowy, dodaje identity i normalizuje wiersze. Następnie mnoży joint = normalized_attention @ joint, zaczynając od identity. Padding ma zerowe wiersze i kolumny na każdym etapie. Wymagamy skończonych, nieujemnych macierzy o poprawnym kształcie oraz niepustych aktywnych wierszy; brak macierzy attention jest błędem.

Odczyt to wiersz pozycji 0 końcowej macierzy. Adapter musi potwierdzić aktywny natywny token CLS w tej pozycji. Pasuje to do obecnych głowic DistilBERT i BERT/HerBERT; przy zmianie architektury trzeba ponownie zweryfikować źródło. Rollout jest niedostępny dla BiLSTM.

Tokeny strukturalne uczestniczą w propagacji. Dopiero przy projekcji na słowa są pomijane, z tą samą polityką offsetów, normalizacji i ucinania co IG. Agregacja sum/mean/max jest jawna; sum domyślnie zachowuje masę widocznych tokenów treści. Nie normalizujemy ponownie wyniku po usunięciu struktury, więc suma słów może być mniejsza od 1. Content_mass i structural_mass opisują surowy wiersz CLS; przy mean/max projected_attribution_sum może różnić się od content_mass.

Metadane określają class_dependent=false, head_fusion=mean, residual=add_identity_then_row_normalize, layer_order=bottom_to_top_left_multiply, source_token=CLS, source_index=0, liczbę warstw, agregację, masy, pokrycie i czas. Target jest dostępny dla comp/suff, ale jego zmiana nie zmienia atrybucji rollout. Wyniki są nieujemną miarą mieszania attention; nie interpretujemy ich jako signed wkładu w logit ani dowodu przyczynowego.

Wariant opiera się na [Abnar i Zuidema, Quantifying Attention Flow in Transformers](https://aclanthology.org/2020.acl-main.385/) i [opisie autorek/autorów algorytmu](https://samiraabnar.github.io/articles/2020-04/attention_flow). Nie dodajemy filtrowania głów ani odrzucania części krawędzi.

## Offsety i dosłowne znaczniki strukturalne

Przegląd ujawnił wcześniejszy błąd wspólnej projekcji: good<mask>film mogło być jedną cechą obejmującą natywny marker. Usunięcie takiej cechy usuwało strukturę. Adapter transformera zapisuje teraz source_words podzielone wokół rzeczywistych źródłowych spanów natywnych markerów, korzystając z pełnej tokenizacji i jej offsetów. IG, gradient × input, metody perturbacyjne, rollout i comp/suff korzystają z tego samego podziału. BiLSTM zachowuje własną dotychczasową tokenizację; treści OOV reprezentowane przez UNK nadal mają normalne spany słów.

Test regresyjny sprawdza oryginalne offsety good i film oraz przetrwanie <mask> we wszystkich zapytaniach metryk i metod dla małych EN/PL transformerów, obejmując sześć metod. Nie zmienia to natywnej predykcji ani wag.

## Użycie

Mała kontrola SHAP na istniejącym checkpointcie:

```bash
uv run python scripts/evaluate_explanations.py \
  --dataset sst2 --family bilstm \
  --checkpoint models/bilstm/sst2.pt \
  --training-manifest results/bilstm_train_run.json \
  --method shap --method-seed 101 --shap-max-evals 1025 \
  --shap-mode delete --diagnostic --limit 2
```

1025 jest tu jawnym budżetem diagnostycznym; nie jest ustawieniem zamrożonym na walidacji. SHAP może korzystać z --split slow, wspólnej wersjonowanej podpróby dla wolnych metod. Zmiana zakresu, budżetu lub seedu tworzy osobny job.

Rollout po odebraniu własnego checkpointu transformera wymaga --method attention_rollout --aggregation sum i rodziny distilbert albo herbert, bez --method-seed. --checkpoint wskazuje katalog modelu wraz z tokenizerem i xai_wrapper.json, a --training-manifest zakończony manifest własnego treningu. Miejsce plików zależy od zwróconego archiwum i trzeba wskazać je jawnie; prototyp nie zastępuje własnego fine-tuningu.

Dla obu metod --target jest opcjonalny. --removals delete mask określa ocenę, natomiast --shap-mode delete|mask określa grę SHAP. Marker samej metody nie trafia do protokołu metryk delete-only, co pozwala na sparowane porównania z inną metodą przy zgodnych pozostałych osiach. Identity/cache wiążą wszystkie nowe parametry, wersję SHAP i hashe źródeł; istniejące joby zachowują dotychczasowe historie.

## Dowody i dalsze wykonanie

Testy obejmują analityczne signed wartości addytywne, dokładne rozwiązanie interakcji dwóch cech i aproksymację interakcji trzech cech zależną od seedu; stały target, minimum budżetu, puste wejście, maskowanie i bounded/deduplicated calls, RNG i kolejność, strukturę, ucinanie oraz wszystkie cztery zadania na małych adapterach. Rollout ma ręczny wzorzec dwóch niesymetrycznych warstw, który wykrywa błędną kolejność mnożenia, średnią głów, residual, padding, niepoprawny backend, CLS i zależność od targetu. Runner sprawdza nowe metody, seed, budżet/agregację, wersję biblioteki, resume, CLI i porównywalność metryk.

results/shap_rollout_verification.json dokumentuje cztery prawdziwe joby SHAP na zapisanych BiLSTM: po dwa przykłady z full_v1, seed 101 i budżet 1025, razem 8 wyjaśnień i 48 rekordów comp/suff. Zweryfikowano wznowienie, historie, fingerprinty wejść i diagnostyczny bootstrap. Osobna część obejmuje 8 wyjaśnień rollout i 48 rekordów na małych losowych prototypach natywnych transformerów czterech zadań; to kontrola implementacji, bez oceny jakości wytrenowanych modeli. Tych dwóch grup nie porównujemy jako badawczych wyników metod.

Pełne runy na odebranych fine-tuningach, replikacje 42/43/44 i 101/102/103, pilotaż czasu/pamięci na zróżnicowanych długościach, wykres błędu IG i analityczna kontrola LR, embeddingi/A-B oraz integracja API/UI pozostają w planie. Obecna paczka nie zamyka całego P4 ani pełnej ewaluacji.

Końcowa regresja: 534 przechodzące testy, 3 lokalne skipy CUDA; lint zmienionego kodu, CLI --help i git diff --check bez błędów. Niezależny przegląd zakończono z poprawką spanów odtworzoną testem RED→GREEN i pełną regresją. Metody mają 42 testy, runner 63, a regresja sąsiadujących markerów obejmuje 12 przypadków. Nie zmieniano zależności, lockfile ani paczki treningowej Colaba.

Po odebraniu czterech archiwów treningowych potwierdzono też rollout na rzeczywistych fine-tuningach seedu 42 dla wszystkich zadań: po jednym przykładzie wersjonowanej próby, 4 kompletne diagnostyczne joby, 24 rekordy delete/mask comp/suff i zweryfikowane wznowienie. EN udostępnia 6 warstw attention, PL 12. Dowód: results/transformer_training_local_verification.json. To uzupełnia wcześniejszą kontrolę prototypów; pełne próby i seedy nadal pozostają do wykonania.
