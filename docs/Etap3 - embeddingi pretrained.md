# Etap 3 - inicjalizacja embeddingów pretrained

## Zakres wykonany

Wdrożono `neural/embeddings.py` oraz integrację przez `hparams.pretrained_embedding` w `neural.training.train_bilstm`. Loader czyta lokalny plik strumieniowo, sprawdza cały plik i zachowuje w pamięci wyłącznie wektory pasujące do słownika zbudowanego na train. Obsługuje GloVe EN bez nagłówka oraz fastText EN/PL w formacie `.vec` z nagłówkiem liczba-wektorów/wymiar. Nie obsługuje binarnego `.bin`, archiwów ani generowania wektorów fastText z subwordów. Nie dodano zależności.

Wyniki testów dotyczą małych syntetycznych plików wektorów i treningu kontrolnego CPU. W kolejnym pakiecie [pobrano i sprawdzono właściwe źródła oraz zmierzono pokrycie train/val](Etap3%20-%20rzeczywiste%20embeddingi%20i%20pilot%20BiLSTM.md). Porównanie jakości scratch/pretrained pozostaje otwarte. Wariant B został później [wdrożony i sprawdzony na CPU](Etap3%20-%20bi-encoder%20B.md); pełne treningi pozostają otwarte.

## Kontrakt konfiguracji

Przykład struktury przekazywanej do `train_bilstm`; pola źródłowe należy wypełnić na podstawie rzeczywiście przygotowanego pliku. Poniższy fragment jest szablonem, nie gotowym ustawieniem eksperymentu.

```python
hparams["embed_dim"] = 300
hparams["pretrained_embedding"] = {
    "kind": "fasttext",  # glove / fasttext
    "path": "/absolute/path/to/vectors.vec",
    "source": "<adres rzeczywistego wydania>",
    "version": "<identyfikator rzeczywistego wydania>",
    "language": "pl",  # en / pl; zgodny ze zbiorem
    "sha256": "<64 znaki SHA-256 rzeczywistego pliku>",
    "trainable": True,
}
```

Wymiar jest jawny i musi zgadzać się z `embed_dim`. Loader odrzuca niezgodny język, brakujące metadane, błędny hash, niepełny nagłówek fastText, złą liczbę wierszy, powtórzony wektor słowa ze słownika, błędny wymiar i wartości niefinitywne. Wagi modelu zmienia dopiero po zakończeniu walidacji. Powtórzenia słów spoza słownika treningowego nie są śledzone. Dopasowanie słów jest dokładne, bez dodatkowego lowercase lub normalizacji wektorów; obowiązuje istniejący tokenizer BiLSTM.

PAD jest zerowy, a UNK, SEP i słowa bez wektorów zachowują inicjalizację scratch kontrolowaną seedem treningu. `trainable=False` zamraża całą macierz, również brakujące słowa i UNK/SEP. Nie jest to zamrażanie wyłącznie znalezionych wektorów. Flaga domyślnie wynosi `True`.

## Metadane i odtwarzalność

Checkpoint zapisuje źródło, wersję, język, SHA-256, format, wymiar, liczbę wektorów źródłowych, liczbę dopasowanych/brakujących typów oraz udział pokrytych typów słownika treningowego. PAD/UNK/SEP są wyłączone z mianownika. To pokrycie typów słownika train, a nie pokrycie wystąpień, wejść po truncation ani testowego OOV. Przy pustym słowniku zwykłych słów pokrycie wynosi `None`. Jawnie zapisano `subword=False`.

Wagi i metadane są samowystarczalne do odczytu checkpointu bez oryginalnego pliku wektorów. Wymaganie gradientu macierzy embeddingów również przechodzi round-trip. Starsze checkpointy bez nowych pól są nadal odczytywane jako scratch z aktualizowalnymi wagami. Gradient względem odłączonego wejścia embeddingowego działa również przy zamrożonej macierzy, co umożliwia IG i gradient × input.

Nie zmieniono domyślnych konfiguracji ani opublikowanych checkpointów scratch. Obecne skrypty publikujące legacy checkpointy nie są jeszcze runnerem porównawczym pretrained. [Osobny runner wariantów](Etap3%20-%20runner%20wariantow%20BiLSTM.md) zapisuje oddzielne identyfikatory, uwzględnia plik wektorów w manifestach i nie przenosi historycznego tuningu scratch. Należy też wybrać konkretne wydania EN/PL i zmierzyć pokrycie oraz koszt na train/val.

## Weryfikacja

`tests/test_pretrained_embeddings.py` obejmuje przypisanie po słowach niezależne od kolejności pliku i słownika, polskie znaki, OOV/PAD/UNK/SEP, integralność i atomowość błędów, trening z aktualizacją i zamrożeniem, zapis/odczyt metadanych i wag, ścieżkę gradientową oraz odczyt starego formatu checkpointu. Trening kontrolny celowo używa tego samego małego frame jako train i val i nie stanowi pomiaru jakości ani generalizacji.

Kontrola końcowa: `uv run --no-sync pytest -q` - 655 passed, 8 skipped (testy CUDA na lokalnym CPU); Ruff dla zmienionych plików Python oraz `git diff --check` bez błędów.

## Kolejny krok

Runner wariantów i katalog źródeł są przygotowane. Bi-encoder B jest również wdrożony. Właściwe pliki i pokrycie są już przygotowane. Należy wykonać pilot CUDA i porównywalne treningi wariantów. Pierwsze porównania wykonać z jawnym budżetem tuningu, wymiarem i liczbą parametrów. Oczekiwanie na komplet wyników XAI PolEmo2, SNLI i CDSC-E pozostaje osobnym zadaniem.
