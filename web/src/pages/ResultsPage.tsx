import { useState } from "react"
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
import { PageHeader } from "@/components/Layout"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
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

function metricText({ mean, sd }: ModelSummary["accuracy"]) {
  const decimal = (value: number) => value.toLocaleString("pl-PL", { minimumFractionDigits: 2, maximumFractionDigits: 2 })
  return sd === null ? `${decimal(mean)}%` : `${decimal(mean)}% ± ${decimal(sd)} p.p.`
}

function AccuracyChart({ rows }: { rows: ModelSummary[] }) {
  const data = rows.map(row => ({
    model: row.model, "Trafność": Number(row.accuracy.mean.toFixed(2)),
    "F1 macro": Number(row.f1.mean.toFixed(2)),
  }))
  return (
    <ResponsiveContainer width="100%" height={Math.max(230, rows.length * 32 + 70)}>
      <BarChart data={data} layout="vertical" margin={{ right: 16 }}>
        <CartesianGrid horizontal={false} strokeDasharray="3 3" />
        <XAxis type="number" domain={[0, 100]} unit="%" />
        <YAxis type="category" dataKey="model" width={134} tick={{ fontSize: 12 }} interval={0} />
        <Tooltip formatter={(value) => `${value}%`} />
        <Legend />
        <Bar isAnimationActive={false} dataKey="Trafność" fill="var(--color-chart-1)" radius={4} />
        <Bar isAnimationActive={false} dataKey="F1 macro" fill="var(--color-chart-3)" radius={4} />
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
          <TableHead className="text-right">Trafność</TableHead>
          <TableHead className="text-right">F1 macro</TableHead>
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
            <TableCell>{row.seed ?? "—"}</TableCell>
            <TableCell className="max-w-40 truncate text-xs text-muted-foreground" title={row.run_id ?? undefined}>
              {row.run_id ?? "Historyczny — bez identyfikatora"}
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
      {baseline.length > 0 && (current.length > 0
        ? <details className="space-y-3">
            <summary className="cursor-pointer text-sm font-medium">Rozkłady danych i wykresy modeli bazowych</summary>
            <FigureGrid figures={baseline} />
          </details>
        : <FigureGrid figures={baseline} />)}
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
  const datasetRows = metrics.filter(row => row.dataset_id === dataset?.id)
  const [split, setSplit] = useState<string>("test")
  const splitRows = datasetRows.filter(row => row.split === split)
  const runs = splitRows.flatMap(row => {
    if (!row.run_id) return []
    const label = row.seed == null ? row.run_id : `seed ${row.seed}`
    return [{ value: row.run_id, label: `${modelLabel(row)} · ${label}` }]
  })
  const rows = splitRows.filter(row => runId === "all" || row.run_id === runId)
  const summary = summarizeMetrics(rows)

  return (
    <>
      <PageHeader
        title="Wyniki modeli"
        featureId="results"
        description="Trafność i macro-F1 Transformerów, wariantów BiLSTM i modeli bazowych EN/PL."
      />
      <div className="mb-4 flex flex-wrap items-end gap-4">
        <Tabs value={language} onValueChange={value => { setLanguage(value as Language); setChosenDataset(null); setRunId("all") }}>
          <TabsList aria-label="Język wyników"><TabsTrigger value="en">Angielski</TabsTrigger><TabsTrigger value="pl">Polski</TabsTrigger></TabsList>
        </Tabs>
        <OptionSelect label="Dataset" value={dataset?.id ?? ""} options={choices.map(d => ({ value: d.id, label: d.title }))}
          onChange={value => { setChosenDataset(value); setRunId("all") }} />
        <OptionSelect label="Przebieg" value={runId}
          options={[{ value: "all", label: "Wszystkie zapisane modele" }, ...runs]} onChange={setRunId} />
        <Button variant="outline" onClick={() => void refetch()}>Odśwież wyniki</Button>
      </div>
      {isError && <Alert variant="destructive"><AlertDescription>{error.message}</AlertDescription></Alert>}
      {isPending && <p role="status">Ładowanie zapisanych metryk…</p>}
      {!isPending && !isError && !rows.length && <p className="mb-4 text-sm text-muted-foreground">Brak zapisanych metryk dla wybranego datasetu i podziału.</p>}
      <Tabs value={split} onValueChange={value => { setSplit(value); setRunId("all") }} className="mb-4">
        <TabsList>
          {SPLITS.map((name) => (
            <TabsTrigger key={name} value={name}>
              {name}
            </TabsTrigger>
          ))}
        </TabsList>
      </Tabs>
      <p className="mb-4 text-sm text-muted-foreground">
        Model większościowy zawsze wybiera klasę najczęstszą w danych treningowych, niezależnie od tekstu.
        To punkt odniesienia: pokazuje, ile można osiągnąć samym zgadywaniem dominującej klasy.
      </p>
      <div className="mb-8 grid gap-4 2xl:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Trafność i F1 macro — {dataset?.title}</CardTitle>
            <CardDescription>Podział: {split}</CardDescription>
          </CardHeader>
          <CardContent>
            {summary.length > 0 && <AccuracyChart rows={summary} />}
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Tabela metryk</CardTitle>
            <CardDescription>
              Dla kilku treningów podajemy średnią ± odchylenie standardowe. n to liczba przykładów w wybranym podziale. Test SST-2 to oficjalna walidacja GLUE.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <SimpleTable rows={summary} columns={[
              { header: "Model", cell: row => row.model },
              { header: "Trafność", cell: row => metricText(row.accuracy), numeric: true },
              { header: "F1 macro", cell: row => metricText(row.f1), numeric: true },
              { header: "n", cell: row => row.n.toLocaleString("pl"), numeric: true },
              { header: "Treningi", cell: row => row.count, numeric: true },
            ]} />
            {rows.length > 0 && <details className="mt-4 space-y-2 text-sm">
              <summary>Wyniki poszczególnych treningów</summary>
              <MetricsTable rows={rows} />
            </details>}
          </CardContent>
        </Card>
      </div>
      {dataset && <>
        <h2 className="mb-2 font-heading text-lg font-semibold">Wykresy uzupełniające — {dataset.title}</h2>
        <p className="mb-4 text-sm text-muted-foreground">
          W macierzy pomyłek każdy wiersz pokazuje, jak model sklasyfikował przykłady z danej klasy.
          Wykresy etapu 3 korzystają z zapisanych wyników testowych.
        </p>
        <FigureGallery language={language} datasetId={dataset.id} />
      </>}
    </>
  )
}
