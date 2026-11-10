import { useState } from "react"
import { useQuery } from "@tanstack/react-query"

import { PageHeader } from "@/components/Layout"
import { LockedOverlay } from "@/components/LockedOverlay"
import { SimpleTable } from "@/components/SimpleTable"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import type { Attribution } from "@/lib/api"
import { highlightParts } from "@/lib/highlights"
import { useFeature } from "@/lib/queries"

const METHOD_NAMES: Record<string, string> = {
  lime: "LIME", shap: "SHAP", ig: "IG", attention_rollout: "Attention rollout",
  grad_x_input: "Gradient × wejście", occlusion: "Okluzja", random: "Ranking losowy",
}
const LABELS = { all: "Wszystkie", entailment: "Wynikanie", neutral: "Neutralność", contradiction: "Sprzeczność" }
const SEGMENTS = { pair: "Cała para", premise: "Przesłanka", hypothesis: "Hipoteza" }

type Label = keyof typeof LABELS
type Segment = keyof typeof SEGMENTS
type TextSegment = Exclude<Segment, "pair">

interface Estimate {
  estimate: number | null
  n: number
  lower?: number
  upper?: number
}
interface SummaryRow {
  label: Label
  segment: Segment
  method: string
  method_seed: number | null
  pair_n: number
  precision: Estimate
  recall: Estimate
  iou: Estimate
}
interface Example {
  example_id: string
  label: Exclude<Label, "all">
  premise: string
  hypothesis: string
  words: { text: string; start: number; end: number; segment: TextSegment }[]
  human: number[]
  methods: { method: string; method_seed: number | null; selected: number[]; iou: number }[]
}
interface Results {
  training_seed: number
  k_percent: number
  cohort_n: number
  eligible_n: number
  summary: SummaryRow[]
  examples: Example[]
}

const percent = new Intl.NumberFormat("pl-PL", {
  style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1,
})
const selectClass = "mt-1 block w-full rounded-md border bg-background px-3 py-2 text-sm"

function estimate(value: Estimate, pairN: number) {
  if (value.estimate === null) return "—"
  const score = percent.format(value.estimate)
  return value.n === pairN ? score : `${score} (n = ${value.n})`
}

function Pair({ example, selected }: { example: Example; selected: number[] }) {
  const attributions: Attribution[] = selected.map(index => {
    const { text, ...position } = example.words[index]
    return { ...position, word: text, kind: "token", importance: 1 }
  })
  return (
    <div className="grid gap-2 sm:grid-cols-2">
      {(["premise", "hypothesis"] as const).map(segment => (
        <div key={segment}>
          <p className="text-xs text-muted-foreground">{SEGMENTS[segment]}</p>
          <p lang="en" className="leading-relaxed">
            {highlightParts(example[segment], attributions, segment).map((part, index) =>
              part.score === undefined ? <span key={index}>{part.text}</span> : (
                <mark key={index} className="rounded bg-amber-200 px-0.5 font-semibold text-amber-950">
                  {part.text}
                </mark>
              ),
            )}
          </p>
        </div>
      ))}
    </div>
  )
}

function SavedResults({ results }: { results: Results }) {
  const [segment, setSegment] = useState<Segment>("pair")
  const [label, setLabel] = useState<Label>("all")
  const [exampleIndex, setExampleIndex] = useState(0)
  const example = results.examples[exampleIndex]
  const rows = results.summary.filter(row => row.segment === segment && row.label === label)
    .sort((a, b) => (b.iou.estimate ?? -1) - (a.iou.estimate ?? -1))

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader><CardTitle>Metryki zgodności</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          <p className="text-sm text-muted-foreground">
            DistilBERT · seed treningu {results.training_seed} · {results.eligible_n} z {results.cohort_n} par
            testowych SNLI z dopasowaną adnotacją i poprawną predykcją · top {results.k_percent}% pozycji.
            Pomijamy kropki dołączone do końca słowa.
          </p>
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="text-sm font-medium">Część pary
              <select className={selectClass} value={segment} onChange={e => setSegment(e.target.value as Segment)}>
                {Object.entries(SEGMENTS).map(([key, title]) => <option key={key} value={key}>{title}</option>)}
              </select>
            </label>
            <label className="text-sm font-medium">Klasa NLI
              <select className={selectClass} value={label} onChange={e => setLabel(e.target.value as Label)}>
                {Object.entries(LABELS).map(([key, title]) => <option key={key} value={key}>{title}</option>)}
              </select>
            </label>
          </div>
          <SimpleTable rows={rows} columns={[
            { header: "Metoda", cell: row => METHOD_NAMES[row.method] ?? row.method },
            { header: "Seed metody", cell: row => row.method_seed ?? "—", numeric: true },
            { header: "Pary", cell: row => row.pair_n, numeric: true },
            { header: "Precision", cell: row => estimate(row.precision, row.pair_n), numeric: true },
            { header: "Recall", cell: row => estimate(row.recall, row.pair_n), numeric: true },
            { header: "IoU", cell: row => estimate(row.iou, row.pair_n), numeric: true },
            { header: "Przedział 95% dla IoU", cell: row => {
              const { lower, upper } = row.iou
              return lower === undefined || upper === undefined
                ? "—" : `${percent.format(lower)} – ${percent.format(upper)}`
            }, numeric: true },
          ]} />
          <p className="text-xs text-muted-foreground">
            Przy zerowym mianowniku wynik dla danej pary jest pomijany. Liczba w nawiasie pokazuje,
            ile par weszło do średniej danej metryki.
          </p>
        </CardContent>
      </Card>
      <Card>
        <CardHeader><CardTitle>Przykłady zaznaczeń</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          <label className="block text-sm font-medium">Para z raportu
            <select className={selectClass} value={exampleIndex} onChange={e => setExampleIndex(Number(e.target.value))}>
              {results.examples.map((item, index) => (
                <option key={item.example_id} value={index}>{LABELS[item.label]} · {item.premise}</option>
              ))}
            </select>
          </label>
          <div className="rounded-lg border p-3">
            <p className="mb-1 font-medium">Zaznaczenia człowieka</p>
            <Pair example={example} selected={example.human} />
          </div>
          {example.methods.map(method => (
            <div className="rounded-lg border p-3" key={method.method}>
              <p className="mb-1 font-medium">
                {METHOD_NAMES[method.method]}{method.method_seed !== null && ` · seed ${method.method_seed}`}
                <span className="ml-2 text-sm text-muted-foreground">IoU {percent.format(method.iou)}</span>
              </p>
              <Pair example={example} selected={method.selected} />
            </div>
          ))}
        </CardContent>
      </Card>
    </div>
  )
}

async function loadResults(): Promise<Results> {
  const response = await fetch(`${import.meta.env.BASE_URL}xai-esnli-agreement.json`)
  if (!response.ok) throw new Error("Nie udało się pobrać wyników e-SNLI.")
  return response.json()
}

export function EsnliPage() {
  const live = useFeature("esnli_agreement")?.status === "live"
  const results = useQuery({
    queryKey: ["saved-esnli-agreement"], queryFn: loadResults, enabled: live, staleTime: Infinity,
  })
  return (
    <>
      <PageHeader
        title="Zgodność z e-SNLI"
        featureId="esnli_agreement"
        description="Porównanie słów wskazanych przez metody XAI z ludzkimi zaznaczeniami."
      />
      <LockedOverlay featureId="esnli_agreement">
        {live && results.isPending && <p role="status">Ładowanie wyników e-SNLI…</p>}
        {results.isError && <p role="alert">Nie udało się wczytać wyników e-SNLI.</p>}
        {results.data && <SavedResults results={results.data} />}
      </LockedOverlay>
    </>
  )
}
