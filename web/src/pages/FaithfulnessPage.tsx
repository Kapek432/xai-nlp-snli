import { useState } from "react"
import { useQuery } from "@tanstack/react-query"
import {
  CartesianGrid,
  ErrorBar,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"

import { PageHeader } from "@/components/Layout"
import { InfoPopover } from "@/components/InfoPopover"
import { LockedOverlay } from "@/components/LockedOverlay"
import { SimpleTable } from "@/components/SimpleTable"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { useFeature } from "@/lib/queries"
import type { RemovalStrategy } from "@/lib/api"
import { REMOVAL_LABELS } from "@/lib/comparison"

const SERIES = [
  { id: "ig", label: "IG", color: "var(--color-chart-1)" },
  { id: "grad_x_input", label: "Gradient × wejście", color: "var(--color-destructive)" },
  { id: "occlusion", label: "Okluzja", color: "var(--color-chart-5)" },
  { id: "lime", label: "LIME", color: "var(--color-chart-3)" },
  { id: "shap", label: "SHAP", color: "var(--color-chart-4)" },
  { id: "attention_rollout", label: "Attention rollout", color: "var(--color-chart-2)" },
  { id: "random", label: "Ranking losowy", color: "var(--color-muted-foreground)" },
] as const
const THRESHOLDS = [1, 5, 10, 20, 50]

type Metric = "comprehensiveness" | "sufficiency"

interface Point {
  removal: RemovalStrategy
  k: number
  metric: Metric
  estimate: number
  lower: number
  upper: number
}

interface DatasetResults {
  id: string
  title: string
  model: string
  n: number
  source: { path: string; sha256: string }
  jobs: { method: string; training_seed: number; method_seed: number | null; points: Point[] }[]
  cost?: {
    device: string
    validation_n: number
    training_seed: number
    method_seed: number
    timings: { method: string; explanation_seconds: number; grid_seconds: number }[]
  }
}

interface MethodPoint extends Point {
  method: string
}

async function loadResults(): Promise<DatasetResults[]> {
  const response = await fetch(`${import.meta.env.BASE_URL}xai-faithfulness.json`)
  if (!response.ok) throw new Error("Nie udało się pobrać zapisanych wyników XAI.")
  return response.json()
}

function percentPoints(value: number) {
  return (value * 100).toLocaleString("pl-PL", { maximumFractionDigits: 2 })
}

function FaithfulnessChart({ points, metric }: { points: MethodPoint[]; metric: Metric }) {
  const rows = THRESHOLDS.map(k => ({
    k,
    ...Object.fromEntries(points.filter(p => p.k === k && p.metric === metric).flatMap(p => [
      [p.method, p.estimate * 100],
      [`${p.method}_ci`, [(p.estimate - p.lower) * 100, (p.upper - p.estimate) * 100]],
    ])),
  }))
  return (
    <Card className="min-w-0">
      <CardHeader>
        <CardTitle>{metric === "comprehensiveness" ? "Comprehensiveness ↑" : "Sufficiency ↓"}</CardTitle>
      </CardHeader>
      <CardContent>
        <ResponsiveContainer width="100%" height={330}>
          <LineChart data={rows} margin={{ bottom: 12, right: 16 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis type="number" dataKey="k" domain={[1, 50]} ticks={THRESHOLDS}
              tickFormatter={k => `${k}%`} label={{ value: "Odsetek najwyżej ocenionych słów", position: "insideBottom", offset: -6 }} />
            <YAxis unit=" p.p." width={66} />
            <ReferenceLine y={0} stroke="var(--color-muted-foreground)" />
            <Tooltip formatter={value => `${Number(value).toLocaleString("pl-PL", { maximumFractionDigits: 2 })} p.p.`}
              labelFormatter={k => `k = ${k}%`} />
            <Legend verticalAlign="top" />
            {SERIES.map(({ id, label, color }) => (
              <Line key={id} dataKey={id} name={label} stroke={color} strokeWidth={2}
                strokeDasharray={id === "random" ? "5 5" : undefined} isAnimationActive={false}>
                <ErrorBar dataKey={`${id}_ci`} stroke={color} width={2} isAnimationActive={false} />
              </Line>
            ))}
          </LineChart>
        </ResponsiveContainer>
      </CardContent>
    </Card>
  )
}

function MethodCosts({ cost, points, testN }: {
  cost: NonNullable<DatasetResults["cost"]>
  points: MethodPoint[]
  testN: number
}) {
  const seconds = (value: number) => value.toLocaleString("pl-PL", { maximumFractionDigits: 4 })
  const rows = [...cost.timings].sort((a, b) => a.explanation_seconds - b.explanation_seconds)
  const metric = (method: string, name: Metric) => {
    const point = points.find(p => p.method === method && p.metric === name && p.k === 20)
    return point ? percentPoints(point.estimate) : "-"
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-1">
          Koszt metod a wierność przy 20% słów
          <InfoPopover label="Jak mierzymy koszt metod">
            <p>Czasy to średnie na przykład. Czas pomiaru metryk obejmuje wszystkie progi i obie strategie perturbacji.</p>
            <p>Comp. i suff. dotyczą wybranej strategii na wspólnych wejściach testowych.</p>
          </InfoPopover>
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <p className="text-sm text-muted-foreground">
          Czas z {cost.validation_n} wejść walidacyjnych na {cost.device} · Wierność z {testN} wejść testowych
        </p>
        <SimpleTable rows={rows} columns={[
          { header: "Metoda", cell: r => SERIES.find(s => s.id === r.method)?.label ?? r.method },
          { header: "Czas wyjaśnienia (s)", cell: r => seconds(r.explanation_seconds), numeric: true },
          { header: "Czas pomiaru metryk (s)", cell: r => seconds(r.grid_seconds), numeric: true },
          { header: "Comp. ↑ (p.p.)", cell: r => metric(r.method, "comprehensiveness"), numeric: true },
          { header: "Suff. ↓ (p.p.)", cell: r => metric(r.method, "sufficiency"), numeric: true },
        ]} />
      </CardContent>
    </Card>
  )
}

function SavedResults({ datasets }: { datasets: DatasetResults[] }) {
  const [datasetId, setDatasetId] = useState("sst2")
  const [training, setTraining] = useState(42)
  const [seed, setSeed] = useState(101)
  const [removal, setRemoval] = useState<RemovalStrategy>("delete")
  const dataset = datasets.find(item => item.id === datasetId)
  if (!dataset) return <p role="alert">Brak zapisanych wyników dla wybranego zbioru.</p>
  const points = SERIES.flatMap(({ id }) => dataset.jobs
    .filter(job => job.method === id && job.training_seed === training && (job.method_seed === null || job.method_seed === seed))
    .flatMap(job => job.points.filter(p => p.removal === removal).map(p => ({ ...p, method: id }))))

  const selectClass = "mt-1 block w-full rounded-md border bg-background px-3 py-2 text-sm"
  return (
    <div className="space-y-4">
      <Card>
        <CardContent className="space-y-3">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <label className="text-sm font-medium">Zbiór
              <select className={selectClass} value={datasetId} onChange={e => setDatasetId(e.target.value)}>
                {datasets.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}
              </select>
            </label>
            <label className="text-sm font-medium">Strategia oceny
              <select className={selectClass} value={removal} onChange={e => setRemoval(e.target.value === "mask" ? "mask" : "delete")}>
                <option value="delete">{REMOVAL_LABELS.delete}</option>
                <option value="mask">{REMOVAL_LABELS.mask}</option>
              </select>
            </label>
            <label className="text-sm font-medium">Seed treningu
              <select className={selectClass} value={training} onChange={e => setTraining(Number(e.target.value))}>
                {[42, 43, 44].map(value => <option key={value}>{value}</option>)}
              </select>
            </label>
            <label className="text-sm font-medium">Seed metod losowych
              <select className={selectClass} value={seed} onChange={e => setSeed(Number(e.target.value))}>
                {[101, 102, 103].map(value => <option key={value}>{value}</option>)}
              </select>
            </label>
          </div>
          <p role="status" className="text-sm text-muted-foreground">
            {dataset.model} · {dataset.title} · {dataset.n} wspólnych wejść testowych · {REMOVAL_LABELS[removal]}
          </p>
          <p className="text-sm text-muted-foreground">
            Comp. mierzy spadek prawdopodobieństwa po wyłączeniu wskazanych słów, a suff. po wyłączeniu pozostałych.
            Słupki pokazują punktowe przedziały bootstrap 95% przy wybranych seedach.
          </p>
        </CardContent>
      </Card>
      <div className="grid gap-4 xl:grid-cols-2">
        <FaithfulnessChart metric="comprehensiveness" points={points} />
        <FaithfulnessChart metric="sufficiency" points={points} />
      </div>
      {dataset.cost && (
        training === dataset.cost.training_seed && seed === dataset.cost.method_seed
          ? <MethodCosts cost={dataset.cost} points={points} testN={dataset.n} />
          : <p className="text-sm text-muted-foreground">
              Porównanie kosztu z wiernością jest dostępne dla seedu treningu {dataset.cost.training_seed}
              {" "}i seedu metod losowych {dataset.cost.method_seed}.
            </p>
      )}
      <details className="space-y-3 text-sm">
        <summary>Wartości i przedziały 95%</summary>
        <SimpleTable rows={points} columns={[
          { header: "Metoda", cell: p => SERIES.find(s => s.id === p.method)?.label ?? p.method },
          { header: "Metryka", cell: p => p.metric === "comprehensiveness" ? "Comp." : "Suff." },
          { header: "k (%)", cell: p => p.k, numeric: true },
          { header: "Średnia (p.p.)", cell: p => percentPoints(p.estimate), numeric: true },
          { header: "Dolna granica (p.p.)", cell: p => percentPoints(p.lower), numeric: true },
          { header: "Górna granica (p.p.)", cell: p => percentPoints(p.upper), numeric: true },
        ]} />
        <p className="break-all text-muted-foreground">Źródło w repozytorium: {dataset.source.path}</p>
      </details>
    </div>
  )
}

export function FaithfulnessPage() {
  const live = useFeature("faithfulness")?.status === "live"
  const results = useQuery({
    queryKey: ["saved-faithfulness"],
    queryFn: loadResults,
    enabled: live,
    staleTime: Infinity,
  })
  return <>
    <PageHeader title="Wierność wyjaśnień" featureId="faithfulness"
      description="Zapisane wyniki comprehensiveness i sufficiency dla usuwania i maskowania słów." />
    <LockedOverlay featureId="faithfulness">
      {results.isPending && <p role="status">Ładowanie zapisanych wyników…</p>}
      {results.isError && <p role="alert">Nie udało się wczytać wyników wierności.</p>}
      {results.data && <SavedResults datasets={results.data} />}
    </LockedOverlay>
  </>
}
