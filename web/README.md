# Frontend (React)

Vite + React + TypeScript + Tailwind + shadcn/ui + Recharts. Backend: FastAPI w `api/`, proxy Vite `/api` → `127.0.0.1:8000`.

Uruchomienie z katalogu głównego repo: [README projektu](../README.md#uruchomienie-aplikacji).

```bash
cd web
npm ci
npm run dev    # http://localhost:5173
npm run build
npm run lint
npm test
```

Strony w `src/pages/`: Eksplorator, Wyniki modeli, Porównanie metod, Wierność, Artefakty NLI, e-SNLI, Ablacje, Postęp.

Zakładki oparte o zapisane eksporty czytają JSON z `web/public/` (wierność, artefakty, e-SNLI, ablacje). Eksplorator i porównanie metod wymagają działającego API oraz lokalnych checkpointów (`/api/models`).
