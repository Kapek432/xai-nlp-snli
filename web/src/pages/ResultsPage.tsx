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
import type { MetricRow } from "@/lib/api"
import { useFigures, useMetrics } from "@/lib/queries"

const SPLITS = ["test", "val", "train"] as const

function modelLabel(row: MetricRow): string {
  if (row.family === "bilstm") return "BiLSTM"
  return row.hypothesis_only ? "TF-IDF (tylko H)" : "TF-IDF + LR"
}

const TASK_TITLES: Record<string, string> = { sst2: "SST-2", snli: "SNLI" }

function AccuracyChart({ rows }: { rows: MetricRow[] }) {
  const models = [...new Set(rows.map(modelLabel))]
  const data = Object.keys(TASK_TITLES).map((task) => {
    const entry: Record<string, string | number> = { task: TASK_TITLES[task] }
    for (const row of rows.filter((item) => item.task === task)) {
      entry[modelLabel(row)] = Number((row.accuracy * 100).toFixed(1))
    }
    return entry
  })
  const colors = ["var(--color-chart-1)", "var(--color-chart-3)", "var(--color-chart-5)"]
  return (
    <ResponsiveContainer width="100%" height={280}>
      <BarChart data={data}>
        <CartesianGrid vertical={false} strokeDasharray="3 3" />
        <XAxis dataKey="task" />
        <YAxis domain={[0, 100]} unit="%" />
        <Tooltip formatter={(value) => `${value}%`} />
        <Legend />
        {models.map((name, index) => (
          <Bar isAnimationActive={false} key={name} dataKey={name} fill={colors[index % colors.length]} radius={4} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  )
}

function MetricsTable({ rows }: { rows: MetricRow[] }) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Zadanie</TableHead>
          <TableHead>Model</TableHead>
          <TableHead className="text-right">Trafność</TableHead>
          <TableHead className="text-right">F1 macro</TableHead>
          <TableHead className="text-right">n</TableHead>
          <TableHead>Przebieg</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {rows.map((row) => (
          <TableRow key={`${row.model}-${row.split}`}>
            <TableCell>{TASK_TITLES[row.task] ?? row.task}</TableCell>
            <TableCell>{modelLabel(row)}</TableCell>
            <TableCell className="text-right tabular-nums">
              {(row.accuracy * 100).toFixed(1)}%
            </TableCell>
            <TableCell className="text-right tabular-nums">
              {(row.f1_macro * 100).toFixed(1)}%
            </TableCell>
            <TableCell className="text-right tabular-nums">{row.n.toLocaleString("pl")}</TableCell>
            <TableCell className="max-w-40 truncate text-xs text-muted-foreground" title={row.run_id ?? undefined}>
              {row.run_id ?? "Historyczny — bez identyfikatora"}
            </TableCell>
          </TableRow>
        ))}
      </TableBody>
    </Table>
  )
}

function FigureGallery() {
  const { data: figures = [] } = useFigures()
  if (!figures.length) {
    return (
      <p className="text-sm text-muted-foreground">
        Brak wykresów w results/figures (uruchom notebook prezentacyjny).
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
  const { data: metrics = [] } = useMetrics()
  const [split, setSplit] = useState<string>("test")
  const rows = metrics.filter((row) => row.split === split)

  return (
    <>
      <PageHeader
        title="Wyniki modeli"
        featureId="results"
        description="Trafność i F1 modeli bazowych (TF-IDF + LR, model tylko na hipotezie, BiLSTM) z plików w results/."
      />
      <Tabs value={split} onValueChange={setSplit} className="mb-4">
        <TabsList>
          {SPLITS.map((name) => (
            <TabsTrigger key={name} value={name}>
              {name}
            </TabsTrigger>
          ))}
        </TabsList>
      </Tabs>
      <div className="mb-8 grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle>Trafność</CardTitle>
            <CardDescription>Podział: {split}</CardDescription>
          </CardHeader>
          <CardContent>
            <AccuracyChart rows={rows} />
          </CardContent>
        </Card>
        <Card>
          <CardHeader>
            <CardTitle>Tabela metryk</CardTitle>
            <CardDescription>
              SST-2 test = oficjalna walidacja GLUE; SNLI trenowany na podzbiorze 50 tys.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <MetricsTable rows={rows} />
          </CardContent>
        </Card>
      </div>
      <h2 className="mb-3 font-heading text-lg font-semibold">Wykresy z analizy</h2>
      <FigureGallery />
    </>
  )
}
