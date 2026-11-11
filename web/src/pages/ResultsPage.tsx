import { useTourDemo } from "@/lib/tour-demo"
import { useState } from "react"
import { TrophyIcon } from "lucide-react"
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"

import { SimpleTable } from "@/components/SimpleTable"
import { InfoPopover } from "@/components/InfoPopover"
import { PageHeader } from "@/components/Layout"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Label } from "@/components/ui/label"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import type { Figure, MetricRow, Language } from "@/lib/api"
import { OptionSelect } from "@/components/OptionSelect"
import { Button } from "@/components/ui/button"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { figuresForDataset } from "@/lib/datasets"
import { useDatasets, useFigures, useMetrics } from "@/lib/queries"

const SPLITS = ["test", "val", "train"] as const
const SPLIT_TITLES: Record<string, string> = { test: "Test", val: "Walidacja", train: "Trening" }
const metricDecimal = new Intl.NumberFormat("pl-PL", { minimumFractionDigits: 2, maximumFractionDigits: 2 })

function modelLabel(row: MetricRow): string {
  if (row.display_name) return row.display_name
  if (row.family === "majority") return "Klasa większościowa"
  if (row.family === "bilstm") return "BiLSTM bazowy"
  if (row.family !== "tfidf") return row.model
  return row.hypothesis_only ? "TF-IDF (tylko H)" : "TF-IDF + LR"
}

const TASK_TITLES: Record<string, string> = { sst2: "SST-2", snli: "SNLI", polemo2: "PolEmo2.0-IN", cdsc_e: "CDSC-E" }

function summarizeMetrics(rows: MetricRow[]) {
  const groups = new Map<string, MetricRow[]>()
  for (const row of rows) {
    const key = JSON.stringify([row.model, row.n])
    const group = groups.get(key) ?? []
    group.push(row)
    groups.set(key, group)
  }
  return Array.from(groups.values(), group => {
    const [first] = group
    const metric = (key: "accuracy" | "f1_macro") => {
      const mean = group.reduce((sum, row) => sum + row[key], 0) / group.length
      const sd = group.length > 1
        ? Math.sqrt(group.reduce((sum, row) => sum + (row[key] - mean) ** 2, 0) / (group.length - 1))
        : null
      return { mean: mean * 100, sd: sd === null ? null : sd * 100 }
    }
    return {
      model: modelLabel(first),
      n: first.n,
      count: group.length,
      accuracy: metric("accuracy"),
      f1: metric("f1_macro"),
    }
  }).sort((a, b) => b.f1.mean - a.f1.mean)
}

type ModelSummary = ReturnType<typeof summarizeMetrics>[number]

function ModelMetric({ metric, bar = false }: { metric: ModelSummary["accuracy"]; bar?: boolean }) {
  return (
    <div>
      <span className="font-medium">{metricDecimal.format(metric.mean)}%</span>
      {metric.sd !== null && (
        <span className="ml-1 text-xs text-muted-foreground">± {metricDecimal.format(metric.sd)} p.p.</span>
      )}
      {bar && (
        <div aria-hidden className="ml-auto mt-1.5 h-1 w-20 overflow-hidden rounded-full bg-muted">
          <div className="h-full rounded-full bg-primary" style={{ width: `${metric.mean}%` }} />
        </div>
      )}
    </div>
  )
}

function LeadingModel({ model, runnerUp, dataset, split }: {
  model: ModelSummary
  runnerUp?: ModelSummary
  dataset: string
  split: string
}) {
  const gap = runnerUp && model.n === runnerUp.n ? model.f1.mean - runnerUp.f1.mean : null
  return (
    <section aria-live="polite"
      className="mb-5 flex flex-wrap items-center justify-between gap-4 rounded-xl bg-primary text-primary-foreground px-4 py-4 sm:px-6">
      <div className="min-w-0">
        <p className="flex items-center gap-2 text-sm font-medium text-primary-foreground/90">
          <TrophyIcon aria-hidden className="size-4" />
          {runnerUp ? "Najwyższe macro-F1 w tym widoku" : "Macro-F1 wybranego modelu"}
        </p>
        <h2 className="mt-1 text-xl font-semibold">{model.model}</h2>
        {gap !== null && gap >= 0.005 && runnerUp && (
          <p className="mt-1 text-sm text-primary-foreground/90">+{metricDecimal.format(gap)} p.p. względem {runnerUp.model}</p>
        )}
      </div>
      <div className="sm:text-right">
        <p className="text-3xl font-semibold tracking-tight tabular-nums sm:text-4xl">
          {metricDecimal.format(model.f1.mean)}%
        </p>
        <p className="mt-1 text-xs text-primary-foreground/90">
          {dataset} · {SPLIT_TITLES[split]} · {model.n.toLocaleString("pl")} wejść
        </p>
      </div>
    </section>
  )
}

function AccuracyChart({ rows }: { rows: ModelSummary[] }) {
  const data = rows.map(row => ({
    model: row.model, "Accuracy": Number(row.accuracy.mean.toFixed(2)),
    "Macro-F1": Number(row.f1.mean.toFixed(2)),
  }))
  return (
    <ResponsiveContainer width="100%" height={Math.max(230, rows.length * 32 + 70)}>
      <BarChart data={data} layout="vertical" margin={{ right: 16 }}>
        <CartesianGrid horizontal={false} strokeDasharray="3 3" />
        <XAxis type="number" domain={[0, 100]} unit="%" />
        <YAxis type="category" dataKey="model" width={134} tick={{ fontSize: 12 }} interval={0} />
        <Tooltip formatter={(value) => `${value}%`} />
        <Legend />
        <Bar isAnimationActive={false} dataKey="Accuracy" fill="var(--color-chart-1)" radius={4} />
        <Bar isAnimationActive={false} dataKey="Macro-F1" fill="var(--color-chart-3)" radius={4} />
      </BarChart>
    </ResponsiveContainer>
  )
}

function MetricsTable({ rows }: { rows: MetricRow[] }) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Dataset</TableHead>
          <TableHead>Model</TableHead>
          <TableHead className="text-right">Accuracy</TableHead>
          <TableHead className="text-right">Macro-F1</TableHead>
          <TableHead className="text-right">n</TableHead>
          <TableHead>Seed</TableHead>
          <TableHead>Przebieg</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((row) => (
          <TableRow key={`${row.model}-${row.split}-${row.run_id}`}>
            <TableCell>{TASK_TITLES[row.task] ?? row.task}</TableCell>
            <TableCell>{modelLabel(row)}</TableCell>
            <TableCell className="text-right tabular-nums">
              {(row.accuracy * 100).toFixed(1)}%
            </TableCell>
            <TableCell className="text-right tabular-nums">
              {(row.f1_macro * 100).toFixed(1)}%
            </TableCell>
            <TableCell className="text-right tabular-nums">{row.n.toLocaleString("pl")}</TableCell>
            <TableCell>{row.seed ?? "-"}</TableCell>
            <TableCell className="max-w-40 truncate text-xs text-muted-foreground" title={row.run_id ?? undefined}>
              {row.run_id ?? "Historyczny - bez identyfikatora"}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

function FigureGallery({ language, datasetId }: { language: Language; datasetId: string }) {
  const { data: allFigures = [] } = useFigures()
  const figures = figuresForDataset(allFigures, language, datasetId)
  if (!figures.length) {
    return (
      <p className="text-sm text-muted-foreground">
        Brak zapisanych wykresów dla tego datasetu.
      </p>
    )
  }
  const current = figures.filter(figure => figure.stage === 3)
  const baseline = figures.filter(figure => figure.stage !== 3)
  return (
    <div className="space-y-4">
      {current.length > 0 && <FigureGrid figures={current} />}
      {baseline.length > 0 && (
        <section className="space-y-3">
          <h3 className="text-sm font-medium">Rozkłady danych i wykresy modeli bazowych</h3>
          <FigureGrid figures={baseline} />
        </section>
      )}
    </div>
  )
}

function FigureGrid({ figures }: { figures: Figure[] }) {
  return (
    <div className="grid gap-4 md:grid-cols-2">
      {figures.map((figure) => (
        <Card key={figure.name}>
          <CardHeader>
            <CardTitle className="text-sm">{figure.title}</CardTitle>
          </CardHeader>
          <CardContent>
            <img src={figure.url} alt={figure.title} className="w-full rounded-md" loading="lazy" />
          </CardContent>
        </Card>
      ))}
    </div>
  )
}

export function ResultsPage() {
  const { data: metrics = [], isPending, isError, error, refetch } = useMetrics()
  const { data: datasets = [] } = useDatasets()
  const [language, setLanguage] = useState<Language>("en")
  const [chosenDataset, setChosenDataset] = useState<string | null>(null)
  const [runId, setRunId] = useState("all")
  const choices = datasets.filter(d => d.language === language)
  const dataset = choices.find(d => d.id === chosenDataset) ?? choices[0]
  const demoDataset = datasets.find(item => item.id === "snli")
  useTourDemo("results-filters", Boolean(demoDataset), () => {
    if (!demoDataset) return
    setLanguage(demoDataset.language)
    setChosenDataset(demoDataset.id)
    setRunId("all")
    setSplit("test")
  })
  const datasetRows = metrics.filter(row => row.dataset_id === dataset?.id)
  const [split, setSplit] = useState<string>("test")
  const splitRows = datasetRows.filter(row => row.split === split)
  const runGroups = new Map<string, MetricRow[]>()
  for (const row of splitRows) {
    if (!row.run_id) continue
    const group = runGroups.get(row.run_id)
    if (group) group.push(row)
    else runGroups.set(row.run_id, [row])
  }
  const runs = Array.from(runGroups, ([value, group]) => {
    const first = group[0]
    const seedLabel = first.seed == null ? value : `seed ${first.seed}`
    const otherModels = group.length > 1 ? ` (+${group.length - 1})` : ""
    return { value, label: `${modelLabel(first)}${otherModels} · ${seedLabel}` }
  })
  const rows = splitRows.filter(row => runId === "all" || row.run_id === runId)
  const summary = summarizeMetrics(rows)

  return (
    <>
      <PageHeader
        title="Wyniki modeli"
        featureId="results"
        description="Accuracy i macro-F1 Transformerów, wariantów BiLSTM i modeli bazowych EN/PL."
      />
      <div data-tour-target="results-filters" className="mb-4 flex flex-wrap items-end gap-4 rounded-xl border bg-card p-4">
        <Tabs className="gap-1.5" value={language} onValueChange={value => { setLanguage(value as Language); setChosenDataset(null); setRunId("all") }}>
          <Label asChild><span id="results-language-label">Język</span></Label>
          <TabsList aria-labelledby="results-language-label"><TabsTrigger value="en">Angielski</TabsTrigger><TabsTrigger value="pl">Polski</TabsTrigger></TabsList>
        </Tabs>
        <OptionSelect label="Zbiór" value={dataset?.id ?? ""} options={choices.map(d => ({ value: d.id, label: d.title }))}
          onChange={value => { setChosenDataset(value); setRunId("all") }} />
        <OptionSelect label="Przebieg" value={runId}
          options={[{ value: "all", label: "Wszystkie zapisane modele" }, ...runs]} onChange={setRunId} />
        <Button variant="outline" onClick={() => void refetch()}>Odśwież wyniki</Button>
        <Tabs value={split} onValueChange={value => { setSplit(value); setRunId("all") }} className="w-full">
          <TabsList aria-label="Podział danych">
            {SPLITS.map(name => <TabsTrigger key={name} value={name}>{SPLIT_TITLES[name]}</TabsTrigger>)}
          </TabsList>
        </Tabs>
      </div>
      {isError && <Alert variant="destructive"><AlertDescription>{error.message}</AlertDescription></Alert>}
      {isPending && <p role="status">Ładowanie zapisanych metryk…</p>}
      {!isPending && !isError && !rows.length && <p className="mb-4 text-sm text-muted-foreground">Brak zapisanych metryk dla wybranego datasetu i podziału.</p>}
      {summary[0] && dataset && (
        <LeadingModel model={summary[0]} runnerUp={summary[1]} dataset={dataset.title} split={split} />
      )}
      <div className="mb-8 grid grid-cols-1 gap-4 2xl:grid-cols-2">
        <Card data-tour-target="results-table" className="min-w-0">
          <CardHeader>
            <CardTitle className="flex items-center gap-1">
              Tabela metryk
              <InfoPopover label="Jak czytać tabelę metryk">
                <p>Dla kilku treningów podajemy średnią ± odchylenie standardowe. Litera n oznacza liczbę przykładów w wybranym podziale.</p>
                <p>Model większościowy wybiera najczęstszą klasę z danych treningowych.</p>
              </InfoPopover>
            </CardTitle>
            {dataset?.id === "sst2" && split === "test" && (
              <CardDescription>Test SST-2 to oficjalna walidacja GLUE.</CardDescription>
            )}
          </CardHeader>
          <CardContent>
            <SimpleTable rows={summary} highlightFirstRow columns={[
              { header: "Model", cell: row => row.model },
              { header: "Accuracy", cell: row => <ModelMetric metric={row.accuracy} />, numeric: true },
              { header: "Macro-F1", cell: row => <ModelMetric metric={row.f1} bar />, numeric: true },
              { header: "n", cell: row => row.n.toLocaleString("pl"), numeric: true },
              { header: "Treningi", cell: row => row.count, numeric: true },
            ]} />
            {rows.length > 0 && <details className="mt-4 space-y-2 text-sm">
              <summary>Wyniki poszczególnych treningów</summary>
              <MetricsTable rows={rows} />
            </details>}
          </CardContent>
        </Card>
        <Card className="min-w-0">
          <CardHeader>
            <CardTitle>Accuracy i macro-F1 · {dataset?.title}</CardTitle>
            <CardDescription>{SPLIT_TITLES[split]}</CardDescription>
          </CardHeader>
          <CardContent>
            {summary.length > 0 && <AccuracyChart rows={summary} />}
          </CardContent>
        </Card>
      </div>
      {dataset && <>
        <h2 className="mb-2 font-heading text-lg font-semibold">Wykresy uzupełniające - {dataset.title}</h2>
        <p className="mb-4 text-sm text-muted-foreground">
          W macierzy pomyłek każdy wiersz pokazuje, jak model sklasyfikował przykłady z danej klasy.
          Wykresy etapu 3 korzystają z zapisanych wyników testowych.
        </p>
        <FigureGallery language={language} datasetId={dataset.id} />
      </>}
    </>
  )
}
