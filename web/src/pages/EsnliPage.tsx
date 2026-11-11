import { useState } from "react"
import { useQuery } from "@tanstack/react-query"

import { PageHeader } from "@/components/Layout"
import { InfoPopover } from "@/components/InfoPopover"
import { LockedOverlay } from "@/components/LockedOverlay"
import { SimpleTable } from "@/components/SimpleTable"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Checkbox } from "@/components/ui/checkbox"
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
  report_example_ids: string[]
  examples: Example[]
}

const percent = new Intl.NumberFormat("pl-PL", {
  style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1,
})
const DEFAULT_METHODS = ["attention_rollout", "ig", "shap", "lime"]
const selectClass = "mt-1 block w-full rounded-md border bg-background px-3 py-2 text-sm"

function estimate(value: Estimate, pairN: number) {
  if (value.estimate === null) return "-"
  const score = percent.format(value.estimate)
  return value.n === pairN ? score : `${score} (n = ${value.n})`
}

function Pair({ example, selected, human = false }: { example: Example; selected: number[]; human?: boolean }) {
  const attributions: Attribution[] = selected.map(index => {
    const { text, ...position } = example.words[index]
    return { ...position, word: text, kind: "token", importance: human || example.human.includes(index) ? 1 : 2 }
  })
  return (
    <div className="grid gap-2 sm:grid-cols-2">
      {(["premise", "hypothesis"] as const).map(segment => (
        <div key={segment}>
          <p className="text-xs text-muted-foreground">{SEGMENTS[segment]}</p>
          <p lang="en" className="leading-relaxed">
            {highlightParts(example[segment], attributions, segment).map((part, index) =>
              part.score === undefined ? <span key={index}>{part.text}</span> : (
                <mark key={index} className={human
                  ? "rounded bg-accent px-0.5 font-semibold text-accent-foreground underline decoration-primary underline-offset-2"
                  : part.score === 2
                    ? "rounded bg-destructive/10 px-0.5 font-semibold text-destructive inset-ring inset-ring-destructive"
                    : "rounded bg-muted px-0.5 font-semibold text-foreground inset-ring inset-ring-muted-foreground"}>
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

function Examples({ results }: { results: Results }) {
  const [label, setLabel] = useState<Label>("all")
  const [query, setQuery] = useState("")
  const [exampleId, setExampleId] = useState("")
  const [methods, setMethods] = useState(DEFAULT_METHODS)
  const [seed, setSeed] = useState(101)
  const needle = query.trim().toLowerCase()
  const matching = results.examples.filter(example =>
    (label === "all" || example.label === label)
    && (example.premise.toLowerCase().includes(needle) || example.hypothesis.toLowerCase().includes(needle)),
  )
  const index = Math.max(0, matching.findIndex(example => example.example_id === exampleId))
  const example = matching[index]
  const methodRows = methods.flatMap(id => example?.methods.filter(method =>
    method.method === id && (method.method_seed === null || method.method_seed === seed),
  ) ?? [])

  function toggleMethod(id: string) {
    setMethods(current => current.includes(id) ? current.filter(method => method !== id) : [...current, id])
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Przeglądaj zaznaczenia w e-SNLI</CardTitle>
        <CardDescription>
          Wybierz parę ze wspólnej próby testowej z adnotacją i poprawną predykcją DistilBERT.
          IoU mierzy, jaki odsetek wszystkich pozycji zaznaczonych przez człowieka lub metodę wskazali oboje.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid items-end gap-3 sm:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
          <label className="block space-y-1.5 text-sm font-medium">
            <span>Szukaj w przesłance lub hipotezie</span>
            <input type="search" className={selectClass} value={query} placeholder="Wpisz fragment zdania po angielsku"
              onChange={event => setQuery(event.target.value)} />
          </label>
          <label className="block text-sm font-medium">Klasa przykładu
            <select className={selectClass} value={label} onChange={event => setLabel(event.target.value as Label)}>
              {Object.entries(LABELS).map(([key, title]) => <option key={key} value={key}>{title}</option>)}
            </select>
          </label>
        </div>
        <p role="status" className="text-sm text-muted-foreground">
          Pasujące pary {matching.length} z {results.examples.length}
        </p>
        {example ? (
          <>
            <label className="block min-w-0 text-sm font-medium">Para testowa
              <select className={selectClass} value={example.example_id} onChange={event => setExampleId(event.target.value)}>
                {matching.map(item => (
                  <option key={item.example_id} value={item.example_id}>
                    {LABELS[item.label]} · {item.premise}{results.report_example_ids.includes(item.example_id) ? " · z raportu" : ""}
                  </option>
                ))}
              </select>
            </label>
            <div className="flex flex-wrap items-center gap-2">
              <Button variant="outline" size="sm" disabled={index === 0}
                onClick={() => setExampleId(matching[index - 1].example_id)}>Poprzednia para</Button>
              <Button variant="outline" size="sm" disabled={index === matching.length - 1}
                onClick={() => setExampleId(matching[index + 1].example_id)}>Następna para</Button>
              <span className="text-sm tabular-nums text-muted-foreground">{index + 1} / {matching.length}</span>
            </div>
            <div className="grid items-start gap-3 sm:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
              <fieldset>
                <legend className="text-sm font-medium">Metody do porównania</legend>
                <div className="mt-2 flex flex-wrap gap-2">
                  {Object.entries(METHOD_NAMES).map(([id, name]) => (
                    <label key={id} className="inline-flex min-h-8 cursor-pointer items-center gap-2 rounded-md border border-border px-2.5 py-1 text-sm transition-colors hover:border-input has-checked:border-primary/40 has-checked:bg-accent has-checked:text-accent-foreground">
                      <Checkbox checked={methods.includes(id)} onChange={() => toggleMethod(id)} />
                      {name}
                    </label>
                  ))}
                </div>
              </fieldset>
              <label className="block text-sm font-medium">Seed LIME, SHAP i rankingu losowego
                <select className={selectClass} value={seed} onChange={event => setSeed(Number(event.target.value))}>
                  {[101, 102, 103].map(value => <option key={value}>{value}</option>)}
                </select>
              </label>
            </div>
            <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-sm text-muted-foreground">
              <span className={example.label === "contradiction"
                ? "rounded bg-destructive/10 px-1.5 font-semibold text-destructive"
                : "rounded bg-muted px-1.5 font-semibold text-foreground"}>
                {LABELS[example.label]}
              </span>
              {methodRows.length > 0 && <span>Czerwony obrys oznacza słowo wskazane tylko przez metodę.</span>}
            </p>
            <div className="rounded-lg border border-l-4 border-l-primary bg-accent/65 p-3">
              <h3 className="mb-1 font-semibold text-accent-foreground">Zaznaczenia człowieka</h3>
              <Pair example={example} selected={example.human} human />
            </div>
            {methodRows.map(method => (
              <div className="rounded-lg border p-3" key={method.method}>
                <h3 className="mb-1 font-medium">
                  {METHOD_NAMES[method.method]}{method.method_seed !== null && ` · seed ${method.method_seed}`}
                  <span className="ml-2 text-sm text-muted-foreground">IoU {percent.format(method.iou)}</span>
                </h3>
                <Pair example={example} selected={method.selected} />
              </div>
            ))}
          </>
        ) : (
          <p className="text-sm text-muted-foreground">Brak par pasujących do wyszukiwania i klasy.</p>
        )}
      </CardContent>
    </Card>
  )
}

function SavedResults({ results }: { results: Results }) {
  const [segment, setSegment] = useState<Segment>("pair")
  const [label, setLabel] = useState<Label>("all")
  const rows = results.summary.filter(row => row.segment === segment && row.label === label)
    .sort((a, b) => (b.iou.estimate ?? -1) - (a.iou.estimate ?? -1))

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-1">
            Metryki zgodności
            <InfoPopover label="Jak liczymy metryki zgodności">
              <p>Pomijamy kropki dołączone do końca słowa.</p>
              <p>Przy zerowym mianowniku wynik dla danej pary jest pomijany. Liczba w nawiasie pokazuje, ile par weszło do średniej danej metryki.</p>
            </InfoPopover>
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <p className="text-sm text-muted-foreground">
            DistilBERT · seed treningu {results.training_seed} · {results.eligible_n} z {results.cohort_n} par
            testowych SNLI z dopasowaną adnotacją i poprawną predykcją · top {results.k_percent}% pozycji.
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
            { header: "Seed metody", cell: row => row.method_seed ?? "-", numeric: true },
            { header: "Pary", cell: row => row.pair_n, numeric: true },
            { header: "Precision", cell: row => estimate(row.precision, row.pair_n), numeric: true },
            { header: "Recall", cell: row => estimate(row.recall, row.pair_n), numeric: true },
            { header: "IoU", cell: row => estimate(row.iou, row.pair_n), numeric: true },
            { header: "Przedział 95% dla IoU", cell: row => {
              const { lower, upper } = row.iou
              return lower === undefined || upper === undefined
                ? "-" : `${percent.format(lower)} - ${percent.format(upper)}`
            }, numeric: true },
          ]} />
        </CardContent>
      </Card>
      <Examples results={results} />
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
