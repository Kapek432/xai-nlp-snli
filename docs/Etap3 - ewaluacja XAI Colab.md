# Etap 3 - ewaluacja XAI w Colabie

Notebook ręczny: `notebooks/06_colab_evaluate_xai.ipynb`. Notebook do długich przebiegów z automatycznym wznowieniem na Google Drive: `notebooks/09_colab_xai_drive_resume.ipynb`. Przygotowano osobne wejścia `results/large/sst2_xai_input.zip`, `snli_xai_input.zip`, `polemo2_xai_input.zip` i `cdsc_e_xai_input.zip`. Każde zawiera trzy własne checkpointy 42/43/44 wraz z historiami i dowodami pochodzenia, wymagane dane, wersjonowane próby XAI oraz źródła runnera. Nie wymaga ponownego treningu. Oryginalne archiwa treningowe pozostają zachowane.

Dla długich przebiegów zalecany jest notebook Drive: sam przeprowadza check, pilot i po jednym brakującym jobie badawczym, po każdym jobie zapisując zweryfikowany ZIP postępu na Drive. Po restarcie środowiska uruchamia się ponownie tylko jego komórkę automatycznego runnera. Dostępny jest też [kontroler CLI z automatycznymi kopiami na komputerze](Etap3%20-%20trwaly%20postep%20Colab%20CLI.md). Poniższa instrukcja opisuje starszy, ręczny wariant notebooka.

## Uruchomienie

W Colabie wybierz środowisko GPU i wgraj notebook. Zacznij od SST-2; dla każdego kolejnego zbioru użyj jego paczki i świeżego projektu. Dataset jest odczytywany z manifestu, więc nie trzeba ręcznie zmieniać zmiennej DATASET.

1. Punkt 1: wgraj jeden `<dataset>_xai_input.zip`. Notebook sprawdza ścieżki i hashe przed rozpakowaniem do nowego katalogu.
2. Punkt 2: zainstaluj zależności. Zachowany zostaje Torch z CUDA dostarczony przez Colab; kod projektu działa w świeżych procesach.
3. Punkt 3: przy nowym przebiegu pozostaw `RESTORE_PROGRESS = False`. Wznowienie opisano poniżej.
4. Punkt 4: pozostaw domyślne `MAX_NEW_JOBS = None`, aby wykonać całą fazę jednym uruchomieniem. Opcjonalny limit liczbowy obejmuje fazy 8 i 9, a nie siedmiometodowy pilot.
5. Punkt 5: wykonaj rzeczywiste testy CUDA i kontrolę własnego checkpointu. Wymagane są brak błędów i skipów, zgodność predykcji CPU/CUDA i native/embedding forward, skończone gradienty, zgodność IG own/Captum i CPU/CUDA oraz poprawny rollout.
6. Punkt 6: wykonaj pilot siedmiu metod na dziesięciu wejściach walidacyjnych o różnych długościach, dla seedu modelu 42 i seedu losowych metod 101. Jest wymagany przed dalszymi fazami.
7. Punkt 7: pobierz `<dataset>_xai_progress.zip`. Wracaj tutaj po kolejnych fragmentach faz 8 i 9, aby zachować postęp na komputerze.
8. Punkt 8: uruchom szybką fazę jeden raz. Po ukończeniu raport pokaże `phase_complete: true` i `completed_phase_jobs: 18`.
9. Punkt 9: uruchom wolną fazę jeden raz. Po ukończeniu raport pokaże `phase_complete: true` i `completed_phase_jobs: 21`.
10. Punkt 10: pobierz `<dataset>_xai_outputs.zip`. Pełny eksport wymaga poprawnej kontroli CUDA, pilota i wszystkich 39 jobów badawczych w zgodnym środowisku.

Pole `complete` opisuje cały plan, a `phase_complete` tylko wybraną fazę. Domyślnie komórki 8 i 9 wykonują całe fazy bez ręcznego powtarzania. Ponowienie po przerwaniu lub błędzie kontynuuje pozostałe zadania. Ukończone joby są pomijane; przerwany job wznawia się od zapisanych przykładów. Można zatrzymać komórkę obliczeniową i po zakończeniu jej procesów wrócić do punktu 7. Nie eksportuj podczas pracy workera.

## Zakres pierwszej ewaluacji

Na zbiór przypada 39 jobów badawczych: trzy seedy treningu, cztery metody deterministyczne i trzy metody losowe z seedami 101/102/103. Szybka faza to IG, gradient × input, attention rollout i random na pełnej próbie XAI. Wolna faza to occlusion, LIME i SHAP na wspólnych 250 ID. Łącznie dla czterech zbiorów są 156 jobów badawczych oraz osobne 28 jobów pilotażu GPU. Seedy metody nie zastępują replikacji treningu.

Pełne próby mają SST-2 872, SNLI 1000, PolEmo2.0-IN 722 i CDSC-E 1000 przykładów. Próba wolnych metod jest zagnieżdżona w pełnej. Porównania szybkich i wolnych metod wymagają jawnego intersection po ID; wspólne źródłowe pliki cohort nie oznaczają identycznej liczby ocenionych przykładów. Nie należy poolować seedów jako niezależnych tekstów ani promować walidacyjnego pilota do wyników testowych.

Konfiguracja pierwszego przebiegu: IG Captum, 50 kroków, PAD, logit i agregacja sum; LIME 500 próbek, width 25 i Ridge alpha 1; SHAP PermutationExplainer z budżetem 2049; batch 8; comp/suff dla k=1/5/10/20/50%, delete i mask, ranking signed oraz stały target. Budżet SHAP musi wystarczyć na co najmniej 2*n+1 widocznych cech, inaczej job kończy się błędem. Parametry nie zamykają siatki ablacji ani dalszego doboru na walidacji. Embeddingi pretrained, wariant B, pozostałe rodziny modeli i integracja aplikacji pozostają w planie.

## Pomiar i wznowienie

Pomiary GPU synchronizują urządzenie przed i po mierzonej operacji. Czas ładowania, warmup, wyjaśnienie i metryki są rozdzielone. Peak allocated zawiera także wagi modelu; peak reserved obejmuje pulę alokatora i może zachowywać wcześniejsze rezerwacje. Peak jest resetowany przy każdym nowym przykładzie. RSS pozostaje maksimum pamięci hosta dla całego procesu i nie oznacza VRAM. Nie przeliczamy pilota CPU na przewidywany czas GPU.

Po usunięciu środowiska Colaba uruchom punkty 1 i 2 z tą samą paczką wejściową, w punkcie 3 ustaw `RESTORE_PROGRESS = True` i wgraj najnowszy pobrany ZIP postępu lub pełnych wyników. Następnie wykonaj punkty 4-6 i kontynuuj odpowiednią fazę; zgodne ukończone zadania zostaną rozpoznane. Zmiana wersji bibliotek lub typu GPU wymaga nowych kontroli i pilota; wyniki różnych kontekstów nie są łączone jako jeden ukończony przebieg.

Eksport zawiera wyniki, atomowy postęp przykładów, historie, logi i dowody kontroli, bez powielania wag. Odtworzenie kontroluje archiwum i integralność zapisanych przykładów przed przeniesieniem plików; odrzuca obcą paczkę wejściową, niedozwolone ścieżki i konflikty istniejących plików. Nie odtwarzaj starszego ZIP-a na nowszy postęp. Samo utworzenie ZIP-a na dysku Colaba nie zabezpiecza przed usunięciem sesji: trzeba go pobrać.

## Weryfikacja lokalna

Dowód budowy i ponownego odczytu czterech rzeczywistych archiwów: `results/xai_colab_bundle_verification.json`. Kontrola obejmuje każdy plik, hashe checkpointów wszystkich 12 modeli, manifesty i liczebności prób. Test przenośności uruchamia plan z rozpakowanego projektu bez dostępu do repozytorium źródłowego. Osobne testy obejmują integralność ZIP-ów, konflikty, ścieżki i symlinki, wznowienie i uszkodzenie nieukończonego postępu oraz wykonanie komórek eksportu notebooka.

Pełna regresja: 568 testów przechodzi, 8 testów wymagających CUDA jest pominiętych. Ruff zmienionych modułów i testów oraz `git diff --check` przechodzą. Przegląd wykrył brak powiązania listy oczekiwanych przykładów nieukończonego joba z hashem w definicji; poprawkę odtworzono testami RED→GREEN dla eksportu i odtworzenia przed zapisem.

Lokalny komputer nie ma CUDA. Testy wymagające rzeczywistego GPU pozostają lokalnie pominięte; przygotowanie paczek i testy CPU nie potwierdzają wykonania nowej ewaluacji CUDA. Ten dowód powstanie dopiero w punkcie 5 notebooka i zostanie związany z konkretną paczką, kodem, checkpointem i środowiskiem.

## Brak katalogu checks przy zapisie dowodu CUDA

Pierwotny notebook nie przygotowywał podkatalogu `checks`, wymaganego przez atomowy zapis wersjonowanego dowodu. Jeżeli po siedmiu przechodzących testach i kontroli własnego modelu pojawia się `FileNotFoundError` z końcówką `checks/.<hash>.json.<id>.tmp`, przyczyną jest katalog wyjściowy. Aktualny punkt 5 notebooka tworzy go przed wywołaniem runnera, także w nowym projekcie i przy ponowieniu. Ta poprawka nie zmienia zamrożonych paczek wejściowych ani ich hashy.

W już otwartej sesji starego notebooka wykonaj poniższą komórkę i ponów punkt 5; restart oraz ponowne wgranie danych nie są potrzebne. Nie edytuj źródeł runnera ani manifestów w rozpakowanej paczce.

```python
for directory in (PROJECT / "results/xai_colab").glob("*/*"):
    if directory.is_dir():
        (directory / "checks").mkdir(exist_ok=True)
```

Test regresyjny odtwarza rzeczywisty atomowy zapis dowodu, przygotowanie nowego katalogu i powtórzenie przy istniejącym katalogu. Początkowo wystąpił ten sam `FileNotFoundError`; po poprawce oba przypadki przechodzą. Nie jest to lokalne wykonanie CUDA.
