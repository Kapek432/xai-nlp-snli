# BiLSTM PL — uruchomienie pełnego treningu w Colab

Status 19.10.2026: kod i notebook gotowe; pełny trening GPU uruchamia użytkownik. Lokalne krótkie treningi na danych syntetycznych służą tylko weryfikacji kodu i nie są publikowane jako wyniki PL.

## Pakiet wejściowy

W repozytorium wykonaj:

```bash
uv run python scripts/package_colab_polish.py
```

Powstaje `results/large/polish_colab_input.zip`: aktualny kod, konfiguracja i zweryfikowane splity PolEmo/CDSC. Bez `.env`, danych EN i starych checkpointów. Pakiet jest już przygotowany lokalnie; po zmianach kodu wygeneruj go ponownie.

## Colab

1. Otwórz `notebooks/03_colab_train_polish_bilstm.ipynb` w Google Colab (File → Upload notebook).
2. Runtime → Change runtime type → GPU.
3. Uruchom komórki kolejno. W komórce upload wgraj `polish_colab_input.zip`.
4. Notebook sprawdza GPU i fingerprinty, trenuje oba datasety, pokazuje historię oraz metryki, następnie pobiera `polish_bilstm_outputs.zip`.

Pełnego notebooka nie uruchamiano zdalnie w tej sesji. Zweryfikowano składnię wszystkich komórek i odpowiednie lokalne ścieżki kodu. Sesja Colab może wymagać ponownego uruchomienia po instalacji zależności; wtedy uruchom komórki ponownie.

## Protokół

- Seed 42, embeddingi scratch, jedna sekwencja P/SEP/H w CDSC, bez dodatkowego gridu tuningu.
- Maks. 12 epok, patience 3, embedding 100, hidden 128, dropout 0.3, lr 0.001, batch 48.
- Selekcja epoki: macro-F1 na walidacji. Test jest raportowany dopiero dla wybranej epoki.
- PolEmo: cztery klasy, limit 256 tokenów. Na train/val obcięcie 7,25%/6,64% (przy 128 byłoby 44,37%/43,71%).
- CDSC: trzy klasy, przesłanka B / hipoteza A, limit 128. Na train/val brak obcięć.
- Parametry, historia, faktyczne urządzenie, metryki klasowe i pokrycie wejść są zapisywane w raporcie i runie.

## Import do lokalnego projektu

Rozpakuj pobrane archiwum **w katalogu repozytorium**. Zawiera:

- `models/bilstm/polemo2.pt` i `models/bilstm/cdsc_e.pt`;
- `results/polemo2_bilstm_*` oraz `results/cdsc_e_bilstm_*` (metryki, raport, manifest);
- pełne katalogi `results/runs/<run_id>/` z checkpointami i kopią źródeł.

Zrestartuj API i kliknij „Odśwież modele/wyniki” w UI. Modele PL są w rejestrze, ale bez checkpointu są oznaczone jako niedostępne. TF-IDF PL, modele EN i ich wyniki nie są zastępowane. Nie kopiuj konfiguracji Colaba na lokalny dysk jako zamiennika własnej konfiguracji.

Po imporcie przekaż oba run_id do uzupełnienia prezentacji i raportu. Istniejące PDF-y celowo mówią, że wyniki BiLSTM PL są jeszcze oczekiwane; samo rozpakowanie nie aktualizuje slajdów ani snapshotu prezentacji.

Alternatywnie lokalny trening ma ten sam interfejs:

```bash
uv run python scripts/train_polish_bilstm.py --dataset polemo2 --device cuda
uv run python scripts/train_polish_bilstm.py --dataset cdsc_e --device cuda
```

Opcję `--device cuda` stosuj tylko przy dostępnym CUDA. Bez `--device` kod wybiera CUDA/MPS/CPU; nie uruchamiano pełnych treningów CPU w tej sesji.
