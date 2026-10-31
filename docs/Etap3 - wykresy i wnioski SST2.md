# Etap 3 - wykresy i pierwsze wnioski SST-2

Przygotowano dziewięć figur w PNG i wektorowym PDF oraz komplet danych. Wszystkie siedem metod porównujemy na tej samej zagnieżdżonej próbie 250 ID (250 różnych hashy wejścia), zachowując 39 oddzielnych warunków modeli/metod. To nie jest ponowne generowanie XAI: analiza korzysta wyłącznie ze zweryfikowanych publikacji odebranych z GPU. Oryginalne wyniki szybkich metod na 872 tekstach pozostają niezmienione.

## Pliki

- [Paczka wszystkich figur, danych i manifestu SHA-256](../results/large/sst2_xai_figures_14607419a32ca9e0_3fdab9d309.zip).

- [Pełny indeks figur](../results/figures/sst2-common250--954175276fd61a9129673a2357361e47110ee81b8e69c45714607419a32ca9e0/README.md), [dane i przedziały](../results/figures/sst2-common250--954175276fd61a9129673a2357361e47110ee81b8e69c45714607419a32ca9e0/statistics.json), [dowód weryfikacji](../results/sst2_xai_figures_verification.json).

- [Krzywe comp - usuwanie](../results/figures/sst2-common250--954175276fd61a9129673a2357361e47110ee81b8e69c45714607419a32ca9e0/sst2_curves_comprehensiveness_delete.png); [comp - maskowanie](../results/figures/sst2-common250--954175276fd61a9129673a2357361e47110ee81b8e69c45714607419a32ca9e0/sst2_curves_comprehensiveness_mask.png).

- [Krzywe suff - usuwanie](../results/figures/sst2-common250--954175276fd61a9129673a2357361e47110ee81b8e69c45714607419a32ca9e0/sst2_curves_sufficiency_delete.png); [suff - maskowanie](../results/figures/sst2-common250--954175276fd61a9129673a2357361e47110ee81b8e69c45714607419a32ca9e0/sst2_curves_sufficiency_mask.png).

- [Metoda minus random: comp, k=20%, usuwanie](../results/figures/sst2-common250--954175276fd61a9129673a2357361e47110ee81b8e69c45714607419a32ca9e0/sst2_paired_k20_comprehensiveness_delete.png); [suff, usuwanie](../results/figures/sst2-common250--954175276fd61a9129673a2357361e47110ee81b8e69c45714607419a32ca9e0/sst2_paired_k20_sufficiency_delete.png).

- [Metoda minus random: comp, k=20%, maskowanie](../results/figures/sst2-common250--954175276fd61a9129673a2357361e47110ee81b8e69c45714607419a32ca9e0/sst2_paired_k20_comprehensiveness_mask.png); [suff, maskowanie](../results/figures/sst2-common250--954175276fd61a9129673a2357361e47110ee81b8e69c45714607419a32ca9e0/sst2_paired_k20_sufficiency_mask.png).

- [Zarejestrowane czasy ukończonych wywołań](../results/figures/sst2-common250--954175276fd61a9129673a2357361e47110ee81b8e69c45714607419a32ca9e0/sst2_publication_wall_times.png).

## Protokół porównania

Wspólne ID pochodzą z dokładnej próby slow. Każda publikacja slow ma ten sam zbiór 250 ID, a pozostałe publikacje zawierają całą tę próbę. Szybkie metody odrzucają w tym opracowaniu pozostałe 622 ID; liczby i hashe wykluczeń zapisano w danych. Odrzucono diagnostyczny pilot. Weryfikacja obejmuje manifesty historii, hashe zapisów, tożsamość checkpointu, targetów i etykiet.

Seedy treningu 42/43/44 stanowią osobne warunki. Random/LIME/SHAP zachowują oddzielne seedy 101/102/103. Kolumny siatek oznaczają seed treningu, a wiersze seed metod losowych. Linie metod deterministycznych powtarzają się w wierszach wyłącznie wizualnie, bez dodatkowych obserwacji lub runów. Wykresy zawierają 780 warunkowych przedziałów dla 39 jobów i 600 przedziałów dla 30 sparowanych kontrastów.

Przedziały są punktowe percentylowe 95%, 1000 resampli po ID, seed bootstrapu 42. Nie obejmują zmienności między treningami ani korekty wielokrotnych porównań. Sparowanie zachowuje checkpoint i wejścia; dla metod losowych random ma ten sam seed metody, dla deterministycznych używamy random101. Punkt k=20% na forest plots wybrano jako ilustrację przed renderowaniem; wszystkie pięć k pozostaje w krzywych i danych. Nie wybieramy automatycznie zwycięzcy na podstawie tych figur.

## Co można powiedzieć o wynikach

1. **Przy usuwaniu 20% słów LIME i SHAP znacznie przewyższają random w comp na tej próbie i konfiguracji.** Różnice comp wynoszą odpowiednio 50,93-62,72 i 50,52-57,77 punktu procentowego w osobno policzonych kombinacjach seedów. Każdy z tych 18 punktowych CI jest dodatni. Zakresy te opisują rozrzut estymat między pokazanymi warunkami, nie są przedziałami ufności ani wynikiem poolingu seedów.

2. **IG i occlusion także dają korzystniejsze comp niż random.** Dla delete i k=20% różnica IG wynosi 27,44-38,64 p.p., occlusion 34,28-40,76 p.p.; wszystkie odpowiadające punktowe CI są dodatnie. Rollout daje mniejszą różnicę 8,35-12,58 p.p. Wartości nie są testem bezpośredniej różnicy IG względem occlusion lub LIME względem SHAP.

3. **Gradient × input jest w comp bliżej randomu.** Przy delete i k=20% różnica wynosi 3,47-4,52 p.p., a każdy z trzech punktowych CI obejmuje zero. Dla maskowania dwa z trzech CI przy tym k są dodatnie. Nie oznacza to równoważności metod; oszacowania są mniej rozstrzygające dla tej konfiguracji.

4. **Suff uzupełnia comp i nie wolno interpretować go jako tej samej wielkości.** Dla delete i k=20% różnica LIME minus random wynosi od -36,67 do -28,65 p.p., a SHAP od -36,36 do -28,65 p.p.; wszystkie odpowiednie CI są ujemne, czyli korzystne dla mniejszej straty po zachowaniu wybranych słów. IG, occlusion i rollout również mają ujemne CI w każdym seedzie treningu w tym punkcie. Gradient × input ma CI obejmujący zero dla treningu 42.

5. **Maskowanie zmienia wartości metryk.** Przy k=20% różnice comp LIME minus random wynoszą 45,11-53,25 p.p., SHAP 44,52-51,01 p.p. Wyniki zachowują korzystny kierunek w pokazanych seedach, ale delete i mask nie są zamienne. Figury pokazują oba protokoły osobno; nie testujemy tu sparowanej różnicy między strategiami.

6. **Koszt przebiegu był skupiony w SHAP.** Ukończone wywołania SHAP zajęły łącznie około 96,1 min, LIME 29,9 min, IG 29,2 min; cała macierz około 173,5 min. To koszt zarejestrowanych wywołań o różnych liczebnościach i liczbie jobów, obejmujący ładowanie/weryfikację/publikację. Nie jest to kontrolowany benchmark szybkości, czas wszystkich prób sesji ani koszt rozliczeniowy GPU.

## Konkretny przykład z przedziałami

Dla checkpointu treningowego 42, k=20%, delete: IG minus random101 ma comp +38,64 p.p. (punktowe CI 95%: +32,61 do +43,72) i suff -30,69 p.p. (-36,30 do -24,71). LIME101 minus random101 ma comp +50,93 p.p. (+45,26 do +56,33), a SHAP101 minus random101 +50,52 p.p. (+44,95 do +56,33). Gradient × input minus random101 ma comp +3,47 p.p. (-1,16 do +8,18). Wszystkie pary korzystają z tych samych 250 ID; nie są to porównania metod bezpośrednio między sobą.

## Ograniczenia i następne kroki

Wynik dotyczy wierności mierzonej perturbacjami w SST-2, a nie dowodu poprawności wyjaśnień, ludzkiej interpretowalności lub przewagi języka EN nad PL. Metody LIME/SHAP/occlusion były konfigurowane z usuwaniem słów; analiza mask nie jest osobnym dostrojeniem ich rankingu do maskowania. CI zakładają niezależne ID, nie stosują klastrowania podobnych tekstów. Porównania k i metod są liczne i nie mają korekty multiplicity. Nie uśredniamy 250 powtórzonych tekstów jako 9750 niezależnych przykładów.

Wszystkie dziewięć figur PNG obejrzano pod kątem etykiet, legend, znaków i przedziałów. Eksporty PDF pochodzą z tych samych figur Matplotlib. Pełna regresja: 641 testów przechodzi, 8 testów CUDA pominięto lokalnie; lint zmienionych plików i git diff --check przechodzą. Nie zmieniano frontendu ani nie uruchamiano nowej pracy GPU.

Kolejnym lokalnym zadaniem jest kontrola poprawności IG: błąd zupełności względem liczby kroków oraz własna implementacja kontra Captum. Nadal czekamy na pełne wyniki XAI PolEmo2, SNLI i CDSC-E, ich walidację i import. Embeddingi GloVe/fastText, wariant B, ablacje i dalsze materiały spotkania pozostają otwarte.

## Odtworzenie

```bash
UV_CACHE_DIR=/private/tmp/xai-plan-uv-cache XDG_CACHE_HOME=/private/tmp/xai-cache MPLCONFIGDIR=/private/tmp/xai-matplotlib uv run --no-sync python scripts/plot_xai_results.py
```

Odtworzenie wymaga lokalnych 39 publikacji i ich historii oraz raportów wskazanych przez results/sst2_xai_statistics_verification.json. Nie wymaga checkpointów, treningu ani ponownego liczenia XAI. Skrypt odrzuca zmienione źródła, zapisuje dane i PNG/PDF, a paczkę ZIP sprawdza przez manifest i sumy wszystkich plików. Wagi oraz duże źródłowe wyniki pozostają poza gitem.
