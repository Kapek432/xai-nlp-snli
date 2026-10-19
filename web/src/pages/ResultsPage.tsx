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
import type { MetricRow, Language } from "@/lib/api"
import { OptionSelect } from "@/components/OptionSelect"
import { Button } from "@/components/ui/button"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { figuresForDataset } from "@/lib/datasets"
import { useDatasets, useFigures, useMetrics } from "@/lib/queries"

const SPLITS = ["test", "val", "train"] as const

function modelLabel(row: MetricRow): string {
  if (row.family === "majority") return "Klasa większościowa"
  if (row.family === "bilstm") return "BiLSTM"
  if (row.family !== "tfidf") return row.model
  return row.hypothesis_only ? "TF-IDF (tylko H)" : "TF-IDF + LR"
}

const TASK_TITLES: Record<string, string> = { sst2: "SST-2", snli: "SNLI", polemo2: "PolEmo2.0-IN", cdsc_e: "CDSC-E" }

function AccuracyChart({ rows }: { rows: MetricRow[] }) {
  const data = rows.map(row => ({
    model: modelLabel(row), "Trafność": Number((row.accuracy * 100).toFixed(1)),
    "F1 macro": Number((row.f1_macro * 100).toFixed(1)),
  }))
  return (
    <ResponsiveContainer width="100%" height={280}>
      <BarChart data={data}>
        <CartesianGrid vertical={false} strokeDasharray="3 3" />
        <XAxis dataKey="model" />
        <YAxis domain={[0, 100]} unit="%" />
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
  const { data: metrics = [], isError, error, refetch } = useMetrics()
  const { data: datasets = [] } = useDatasets()
  const [language, setLanguage] = useState<Language>("en")
  const [chosenDataset, setChosenDataset] = useState<string | null>(null)
  const [runId, setRunId] = useState("all")
  const choices = datasets.filter(d => d.language === language)
  const dataset = choices.find(d => d.id === chosenDataset) ?? choices[0]
  const datasetRows = metrics.filter(row => row.dataset_id === dataset?.id)
  const runs = [...new Set(datasetRows.map(row => row.run_id).filter((id): id is string => Boolean(id)))]
  const [split, setSplit] = useState<string>("test")
  const rows = datasetRows.filter(row => row.split === split && (runId === "all" || row.run_id === runId))

  return (
    <>
      <PageHeader
        title="Wyniki modeli"
        featureId="results"
        description="Trafność i macro-F1 modeli EN/PL oraz analiza rozkładów klas, cech i błędów."
      />
      <div className="mb-4 flex flex-wrap items-end gap-4">
        <Tabs value={language} onValueChange={value => { setLanguage(value as Language); setChosenDataset(null); setRunId("all") }}>
          <TabsList aria-label="Język wyników"><TabsTrigger value="en">Angielski</TabsTrigger><TabsTrigger value="pl">Polski</TabsTrigger></TabsList>
        </Tabs>
        <OptionSelect label="Dataset" value={dataset?.id ?? ""} options={choices.map(d => ({ value: d.id, label: d.title }))}
          onChange={value => { setChosenDataset(value); setRunId("all") }} />
        <OptionSelect label="Przebieg" value={runId}
          options={[{ value: "all", label: "Wszystkie zapisane modele" }, ...runs.map(id => ({ value: id, label: id }))]} onChange={setRunId} />
        <Button variant="outline" onClick={() => void refetch()}>Odśwież wyniki</Button>
      </div>
      {isError && <Alert variant="destructive"><AlertDescription>{error.message}</AlertDescription></Alert>}
      {!isError && !rows.length && <p className="mb-4 text-sm text-muted-foreground">Brak zapisanych metryk dla wybranego datasetu i podziału.</p>}
      <Tabs value={split} onValueChange={setSplit} className="mb-4">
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
      <div className="mb-8 grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Trafność i F1 macro — {dataset?.title}</CardTitle>
            <CardDescription>Podział: {split}</CardDescription>
          </CardHeader>
          <CardContent>
            {rows.length > 0 && <AccuracyChart rows={rows} />}
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Tabela metryk</CardTitle>
            <CardDescription>
              Wyniki w obrębie jednego datasetu. SST-2 test to walidacja GLUE; dane PL zachowują oficjalny test.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <MetricsTable rows={rows} />
          </CardContent>
        </Card>
      </div>
      {dataset && <>
        <h2 className="mb-2 font-heading text-lg font-semibold">Analiza datasetu — {dataset.title}</h2>
        <p className="mb-4 text-sm text-muted-foreground">
          Rozkłady klas obejmują train, val i test. Wykresy modeli przedstawiają zapisane wyniki,
          niezależnie od filtrów podziału i przebiegu powyżej.
        </p>
        {language === "en" && <p className="mb-4 text-sm text-muted-foreground">
          Dla EN dostępne są porównania train / val / test. Historia kolejnych epok nie została zapisana
          w checkpointach, dlatego nie pokazujemy krzywych treningu.
        </p>}
        <FigureGallery language={language} datasetId={dataset.id} />
      </>}
    </>
  )
}
