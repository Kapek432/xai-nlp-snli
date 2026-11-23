import { useTourDemo } from "@/lib/tour-demo"
import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"

import { OptionSelect } from "@/components/OptionSelect"
import { PageHeader } from "@/components/Layout"
import { LockedOverlay } from "@/components/LockedOverlay"
import { SimpleTable } from "@/components/SimpleTable"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { useFeature } from "@/lib/queries"

const DATASETS: Record<string, string> = { sst2: "SST-2", snli: "SNLI", polemo2: "PolEmo2.0-IN", cdsc_e: "CDSC-E" }
const LABELS: Record<string, string> = {
  reference: "Referencja", "baseline:zero": "Baseline zerowy",
  "baseline:mean_training_embedding": "Średni embedding treningowy",
  "aggregation:mean": "Agregacja: średnia", "aggregation:max": "Agregacja: maks. |atrybucji|",
  "score:probability": "Prawdopodobieństwo",
}
const points = new Intl.NumberFormat("pl-PL", { maximumFractionDigits: 2 })
const errorFormat = new Intl.NumberFormat("pl-PL", { maximumFractionDigits: 4 })

type Removal = "delete" | "mask"
type Metric = "comprehensiveness" | "sufficiency"

interface Point {
  removal: Removal
  k_percent: number
  metric: Metric
  mean: number
  delta_vs_reference: { estimate: number; lower: number; upper: number }
}
interface Condition {
  id: string
  settings: { n_steps: number }
  mean_abs_completeness_delta: number
  metrics: Point[]
}
interface Dataset {
  id: string
  model: string
  n: number
  pilot_n: number
  conditions: Condition[]
}
interface Results {
  per_class: number
  datasets: Dataset[]
}

function AblationGuide() {
  return (
    <Card className="bg-accent/40">
      <CardHeader>
        <CardTitle>Co to jest ablacja?</CardTitle>
        <CardDescription>
          Zmieniamy jedno ustawienie Integrated Gradients (IG) i sprawdzamy, jak wpływa na wyjaśnienie.
          Dla każdego wariantu używamy tych samych wejść walidacyjnych, tego samego modelu i tej samej klasy docelowej.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4 text-sm">
        <p>
          <strong>Ustawienie referencyjne</strong> zaczyna od tokenu PAD, sumuje wkłady podsłów do wyniku słowa,
          wyjaśnia logit (wynik modelu przed przeliczeniem na prawdopodobieństwo) i używa 50 kroków obliczeń.
        </p>
        <dl className="grid gap-x-6 gap-y-3 sm:grid-cols-2">
          <div>
            <dt className="font-medium">Punkt odniesienia</dt>
            <dd className="text-muted-foreground">Od jakiej reprezentacji wejścia IG zaczyna pomiar wkładu słów.</dd>
          </div>
          <div>
            <dt className="font-medium">Agregacja podsłów</dt>
            <dd className="text-muted-foreground">Jak łączymy wkłady części tokenizowanego słowa w jeden wynik.</dd>
          </div>
          <div>
            <dt className="font-medium">Skala wyjścia</dt>
            <dd className="text-muted-foreground">Czy IG wyjaśnia logit, czy prawdopodobieństwo tej samej klasy.</dd>
          </div>
          <div>
            <dt className="font-medium">Liczba kroków</dt>
            <dd className="text-muted-foreground">W ilu punktach między odniesieniem a właściwym wejściem obliczamy gradient.</dd>
          </div>
        </dl>
        <div className="space-y-2 border-t pt-3">
          <p>
            <strong>Tabela.</strong> Comp. pokazuje, o ile spada prawdopodobieństwo po usunięciu lub zamaskowaniu
            wskazanych słów. W suff. zachowujemy te słowa, a zmieniamy resztę. Wysokie comp. i niskie suff. to
            pożądane wartości. Δ pokazuje różnicę względem referencji w punktach procentowych.
          </p>
          <p>
            <strong>Wykres.</strong> Completeness error pokazuje, jak dokładnie suma wkładów odtwarza zmianę logitu
            między punktem odniesienia a wejściem. Na przykład więcej kroków może zmniejszyć ten błąd,
            choć zestaw najwyżej ocenionych słów pozostaje taki sam.
          </p>
        </div>
      </CardContent>
    </Card>
  )
}

function SavedResults({ results }: { results: Results }) {
  const [datasetId, setDatasetId] = useState("sst2")
  const [removal, setRemoval] = useState<Removal>("delete")
  const [threshold, setThreshold] = useState(20)
  useTourDemo("ablation-filters", true, () => setThreshold(10))
  const dataset = results.datasets.find(item => item.id === datasetId)
  if (!dataset) return <p role="alert">Brak wyników dla wybranego zbioru.</p>

  const steps = dataset.conditions
    .filter(item => item.id === "reference" || item.id.startsWith("n_steps:"))
    .map(item => ({ steps: item.settings.n_steps, error: item.mean_abs_completeness_delta }))
    .sort((a, b) => a.steps - b.steps)
  const point = (condition: Condition, metric: Metric) => condition.metrics.find(item =>
    item.removal === removal && item.k_percent === threshold && item.metric === metric)
  const mean = (condition: Condition, metric: Metric) => {
    const value = point(condition, metric)
    return value ? points.format(value.mean * 100) : "-"
  }
  const delta = (condition: Condition, metric: Metric) => {
    const value = point(condition, metric)?.delta_vs_reference
    if (!value || condition.id === "reference") return "-"
    const [estimate, lower, upper] = [value.estimate, value.lower, value.upper].map(x => points.format(x * 100))
    return `${estimate} [${lower}; ${upper}]`
  }

  return (
    <div className="space-y-4">
      <AblationGuide />
      <Card>
        <CardHeader><CardTitle>Wierność wyjaśnień IG</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          <p role="status" className="text-sm text-muted-foreground">
            {dataset.model.startsWith("distilbert") ? "DistilBERT" : "HerBERT"} · seed treningu 42 · {dataset.n}
            {" "}wejść walidacyjnych, po {results.per_class} na klasę. Próba zawiera {dataset.pilot_n} wejść z pilotażu.
          </p>
          <div data-tour-target="ablation-filters" className="grid gap-3 sm:grid-cols-3">
            <OptionSelect label="Zbiór" value={datasetId} onChange={setDatasetId}
              options={results.datasets.map(item => ({ value: item.id, label: DATASETS[item.id] }))} />
            <OptionSelect label="Strategia oceny" value={removal}
              onChange={value => setRemoval(value === "mask" ? "mask" : "delete")}
              options={[{ value: "delete", label: "Usuwanie" }, { value: "mask", label: "Maskowanie" }]} />
            <OptionSelect label="Próg wyboru słów" value={String(threshold)}
              onChange={value => setThreshold(Number(value))}
              options={[1, 5, 10, 20, 50].map(k => ({ value: String(k), label: `${k}%` }))} />
          </div>
          <div data-tour-target="ablation-table">
            <SimpleTable rows={dataset.conditions} columns={[
              { header: "Wariant", cell: row => LABELS[row.id] ?? `${row.settings.n_steps} kroków` },
              { header: "Comp. ↑ (p.p.)", cell: row => mean(row, "comprehensiveness"), numeric: true },
              { header: "Δ Comp. [95%]", cell: row => delta(row, "comprehensiveness"), numeric: true },
              { header: "Suff. ↓ (p.p.)", cell: row => mean(row, "sufficiency"), numeric: true },
              { header: "Δ Suff. [95%]", cell: row => delta(row, "sufficiency"), numeric: true },
            ]} />
          </div>
          <p className="text-sm text-muted-foreground">
            Nawiasy pokazują punktowe przedziały bootstrap 95% dla różnic liczonych na tych samych wejściach.
          </p>
        </CardContent>
      </Card>
      <Card>
        <CardHeader><CardTitle>Completeness error a liczba kroków</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          <p className="text-sm text-muted-foreground">
            Średni bezwzględny błąd w jednostkach logitu. Na wykresie zmienia się tylko liczba kroków.
          </p>
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={steps} margin={{ left: 12, right: 20 }}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="steps" type="number" domain={[16, 128]} ticks={[16, 32, 50, 64, 128]} />
              <YAxis width={70} tickFormatter={value => errorFormat.format(value)} />
              <Tooltip labelFormatter={value => `${value} kroków`}
                formatter={value => [errorFormat.format(Number(value)), "Completeness error (logit)"]} />
              <Line dataKey="error" stroke="var(--color-chart-1)" strokeWidth={2} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </CardContent>
      </Card>
    </div>
  )
}

async function loadResults(): Promise<Results> {
  const response = await fetch(`${import.meta.env.BASE_URL}xai-ig-ablations.json`)
  if (!response.ok) throw new Error("Nie udało się pobrać wyników ablacji.")
  return response.json()
}

export function AblationsPage() {
  const live = useFeature("ablations")?.status === "live"
  const results = useQuery({
    queryKey: ["saved-ig-ablations"], queryFn: loadResults, enabled: live, staleTime: Infinity,
  })
  return (
    <>
      <PageHeader title="Ablacje" featureId="ablations"
        description="Wpływ punktu odniesienia, agregacji podsłów, skali wyjścia i liczby kroków na Integrated Gradients." />
      <LockedOverlay featureId="ablations">
        {live && results.isPending && <p role="status">Ładowanie wyników ablacji…</p>}
        {results.isError && <p role="alert">Nie udało się wczytać wyników ablacji.</p>}
        {results.data && <SavedResults results={results.data} />}
      </LockedOverlay>
    </>
  )
}
