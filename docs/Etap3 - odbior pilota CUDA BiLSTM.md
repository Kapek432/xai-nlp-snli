# Etap 3 - odbiór pilota CUDA BiLSTM

Odebrano `bilstm_pilot_41313cab2658_9519136e.zip` z Downloads. Użytkownik podał około 5 minut na cały przebieg; to informacja użytkownika obejmująca uruchomienie notebooka, a nie pomiar wall-clock zapisany przez worker. ZIP przeszedł kontrolę CRC, inwentarza i SHA-256, a wszystkie 15 przypadków pasuje do pakietu wejściowego `41313cab265802f8fed67fe404eaf4f1739795e9c0521fb5d661f4d26e5dde12`.

## Wynik kontroli

- Komplet 15/15: scratch/GloVe/fastText EN, scratch/fastText PL, osobne A/B dla SNLI i CDSC-E.
- Wszystkie raporty: CUDA, Tesla T4, `cuda_validated: true`, batch 64, h=256, 300d i trzy kroki treningowe; maski i ścieżka gradientowa XAI działają.
- Maksymalny szczyt pamięci zaalokowanej podczas treningu: 646629376 bajtów, czyli 616,67 MiB. Największa rezerwacja treningowa: 766 MiB; największa rezerwacja przy kontroli XAI: 784 MiB. Rezerwacja zawiera pulę alokatora i nie jest równa pamięci aktywnych tensorów ani całemu użyciu GPU z zewnętrznego monitora.
- Po pierwszym kroku inicjalizującym stany optymalizatora kolejne kroki zajmowały około 0,022-0,110 s. Nie przeliczamy tych trzech powtórzeń na czas pełnego tuningu ani pełnych epok.
- Maksymalna bezwzględna różnica prawdopodobieństw zwykłej predykcji i ścieżki embeddingowej: 5,96e-8.

Sprawdzono identyfikator i dokładną macierz wejścia, wszystkie fingerprinty danych/kodu/compactów, ustawienia pilota, długości, urządzenie, dodatnie i skończone czasy, relacje allocated/reserved/całkowita pamięć GPU oraz tolerancję zgodności predykcji. Sprawdzamy pochodzenie i spójność zapisanych pomiarów; archiwum nie jest niezależną sprzętową atestacją wykonania. Oryginalnego ZIP w Downloads nie zmieniono.

## Artefakty i odtworzenie

Raport odbioru: `results/bilstm_cuda_pilot_import_verification.json`. Zawiera wszystkie joby, hashe obu archiwów, ich powiązanie oraz podsumowanie pamięci. Zgodne surowe raporty są odłożone w `results/large/bilstm_cuda_pilot_import/<sha256-archiwum>/`. Pierwotny lokalny raport diagnostyki CPU pozostał osobnym historycznym dowodem; nie podmieniono jego pól na pomiary CUDA.

```bash
uv run --no-sync python scripts/import_bilstm_cuda_pilot.py \
  --input results/large/bilstm_training_input_6d352978.zip \
  --results /Users/klipiec/Downloads/bilstm_pilot_41313cab2658_9519136e.zip
```

Testy importera i pakietu: 11 passed. Obejmują także ponownie przeliczone sumy ZIP przy fałszywym urządzeniu CPU, błędnym fingerprintcie wejścia, niemożliwej pamięci, ujemnym czasie i niezgodnej konfiguracji. Taki wynik jest odrzucany przed ekstrakcją. Ruff dla nowych plików i `git diff --check` przeszły.

## Wniosek i następny krok

W zakresie wykonanego pilota ustawienia zmieściły się na T4 z dużym zapasem. Nie ma na tej podstawie potrzeby zmniejszania obecnej siatki; to nie dowód ukończenia treningów, jakości modeli ani kosztu pełnego IG/LIME/SHAP. Program pilota sprawdzał pojedynczy gradient logitu, a nie całą serię atrybucji.

Kontrola CUDA/VRAM jest odebrana. Następny krok przed dużą macierzą to trwałe kopie wyników i wznowienie ukończonych prób między VM, z zachowaniem identycznego kontekstu danych, wektorów, konfiguracji i kodu. Dopiero potem uruchamiamy pełny tuning i końcowe seedy. Nadal oczekujemy kompletu wcześniejszych wyników XAI Transformerów PolEmo2, SNLI i CDSC-E; ten pilot nie zamyka tamtych przebiegów.
