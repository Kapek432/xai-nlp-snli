# web: aplikacja React

Vite + React + TypeScript + Tailwind + shadcn/ui + Recharts. Dane z API FastAPI (`api/`) przez proxy `/api` na `127.0.0.1:8000`.

```bash
npm install
npm run dev      # http://localhost:5173 (API musi działać: uv run uvicorn api.main:app --reload)
npm run build
npm run lint
```

- `src/pages/` - strony (Eksplorator, Wyniki, Porównanie metod, Wierność, Artefakty, e-SNLI, Ablacje, Postęp)
- `src/components/LockedOverlay.tsx` - nakładka "Dostępne w Etapie X" sterowana przez `/api/capabilities`
- `src/mocks/` - dane przykładowe dla widoków jeszcze zablokowanych
- `src/components/ui/` - komponenty wygenerowane przez shadcn/ui

Eksplorator obsługuje wybór EN/PL, sentyment/NLI i datasetu na podstawie `/api/datasets`. TF-IDF PolEmo2.0-IN oraz CDSC-E (para/hipoteza) mają rzeczywiste checkpointy po uruchomieniu treningów PL. Wyniki można filtrować po języku, zbiorze danych i runie; wykres porównuje accuracy i macro-F1 w obrębie jednego datasetu. Instrukcja treningu: [`docs/PL - przygotowanie danych.md`](../docs/PL%20-%20przygotowanie%20danych.md).

Galeria analiz filtruje wykresy po metadanych języka i datasetu (`/api/figures`). PL: `uv run python scripts/analyze_polish.py` w katalogu repozytorium. Wykresy statyczne opisują zapisane przebiegi, niezależnie od filtrów tabeli metryk. Postęp uwzględnia zbiory EN/PL i planowany HerBERT, embeddingi oraz bi-encoder.
