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
