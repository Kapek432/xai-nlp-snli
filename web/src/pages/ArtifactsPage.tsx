import { useState } from "react"
import { useMutation, useQuery } from "@tanstack/react-query"
import { Loader2Icon } from "lucide-react"

import { ProbabilityBars } from "@/components/charts"
import { HighlightedText } from "@/components/HighlightedText"
import { LockedOverlay } from "@/components/LockedOverlay"
import { PageHeader } from "@/components/Layout"
import { SectionCard } from "@/components/SectionCard"
import { SimpleTable } from "@/components/SimpleTable"
import { TextInputs } from "@/components/TextInputs"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { labelText } from "@/lib/datasets"
import { modelProbability } from "@/lib/format"
import { useFeature, useModels } from "@/lib/queries"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Textarea } from "@/components/ui/textarea"
import type { ModelInfo, ModelInput } from "@/lib/api"
import { runModel, type RunResult } from "@/lib/run"

const NLI_DATASETS = { snli: "SNLI", cdsc_e: "CDSC-E" }
type NliDataset = keyof typeof NLI_DATASETS

const WALKTHROUGH_EXAMPLES = {
  snli: {
    input: { premise: "A man plays guitar on stage.", hypothesis: "Someone is performing music." },
    replacement: "A man is washing dishes in the kitchen.",
  },
  cdsc_e: {
    input: { premise: "Mężczyzna gra na gitarze na scenie.", hypothesis: "Ktoś gra na gitarze." },
    replacement: "Nikt nie gra na gitarze. W pokoju jest cicho.",
  },
}

interface ComparisonRun {
  role: "original" | "replacement" | "hypothesis"
  label: string
  model: ModelInfo
  input: ModelInput
}

interface Compared extends ComparisonRun {
  result: RunResult | null
  error: string | null
}

async function compareModels(runs: ComparisonRun[]): Promise<Compared[]> {
  const settled = await Promise.allSettled(runs.map(({ model, input, role }) =>
    runModel(model.id, input, model.family === "tfidf" && role !== "replacement" ? "linear_weights" : null, 8),
  ))
  return runs.map((run, index) => {
    const outcome = settled[index]
    return {
      ...run,
      result: outcome.status === "fulfilled" ? outcome.value : null,
      error: outcome.status === "rejected" ? String(outcome.reason?.message ?? outcome.reason) : null,
    }
  })
}

function ComparedCard({ item }: { item: Compared }) {
  return (
    <div className="rounded-lg border p-4">
      <h3 className="text-sm font-semibold">{item.label}</h3>
      <p className="text-sm text-muted-foreground">{item.model.title}</p>
      {item.error && <p role="alert" className="mt-2 text-sm text-destructive">{item.error}</p>}
      {item.result && (
        <>
          <p className="mt-2 font-heading text-xl font-semibold">
            {labelText(item.result.prediction.predicted_label)}
          </p>
          <div className="my-3">
            <ProbabilityBars prediction={item.result.prediction} />
          </div>
          {item.result.explanation && (
            <>
              <p className="mb-1 text-xs text-muted-foreground">Wkłady cech TF-IDF w hipotezie</p>
              <HighlightedText
                text={item.input.hypothesis ?? ""}
                attributions={item.result.explanation.attributions}
                segment="hypothesis"
              />
            </>
          )}
        </>
      )}
    </div>
  )
}

function NliWalkthrough() {
  return (
    <Card className="mb-4 bg-accent/40">
      <CardHeader>
        <CardTitle>Jak sprawdzamy, czy model korzysta z przesłanki?</CardTitle>
        <CardDescription>
          W NLI model ocenia, czy hipoteza wynika z przesłanki, jest z nią sprzeczna lub jest neutralna.
          Pewne sformułowania w hipotezie mogą zdradzać etykietę nawet bez kontekstu. To przykład artefaktu danych.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <ol className="grid list-decimal gap-4 pl-5 text-sm md:grid-cols-3 md:gap-7">
          <li className="pl-1">
            <p className="font-medium">Sprawdź samą hipotezę</p>
            <p className="text-muted-foreground">W pierwszej tabeli TF-IDF widzi tylko hipotezę. Wysoka accuracy pokazuje, że w hipotezach są wskazówki o etykiecie.</p>
          </li>
          <li className="pl-1">
            <p className="font-medium">Podmień przesłankę</p>
            <p className="text-muted-foreground">Transformer dostaje nową przesłankę i tę samą hipotezę. Duży spadek pewności pierwotnej klasy wskazuje, że model reaguje na zmianę kontekstu.</p>
          </li>
          <li className="pl-1">
            <p className="font-medium">Porównaj z wyjaśnieniem</p>
            <p className="text-muted-foreground">Druga tabela sprawdza, czy metody XAI przypisują więcej ważności hipotezie w parach, na których model słabiej reaguje na podmianę.</p>
          </li>
        </ol>
        <a href="#nli-demo" className="inline-block text-sm font-medium underline underline-offset-4">
          Wypróbuj podmianę na przykładzie
        </a>
      </CardContent>
    </Card>
  )
}

function NliDemo({ dataset }: { dataset: NliDataset }) {
  const [input, setInput] = useState<ModelInput>({})
  const [replacement, setReplacement] = useState("")
  const [pairId, setPairId] = useState("")
  const [baselineId, setBaselineId] = useState<string | null>(null)
  const models = useModels()
  const compare = useMutation({ mutationFn: compareModels })
  const available = models.data?.filter(model =>
    model.dataset_id === dataset && model.available && model.status === "live",
  ) ?? []
  const pairModels = available.filter(model => !model.hypothesis_only)
  const baselines = available.filter(model => model.hypothesis_only)
  const pair = pairModels.find(model => model.id === pairId)
    ?? pairModels.find(model => model.family === "distilbert" || model.family === "herbert")
    ?? pairModels[0]
  const baseline = baselineId === "" ? undefined : baselines.find(model => model.id === baselineId) ?? baselines[0]

  const results = compare.data
  const original = results?.find(row => row.role === "original")?.result?.prediction
  const changed = results?.find(row => row.role === "replacement")?.result?.prediction
  const changedIndex = original && changed ? changed.labels.indexOf(original.predicted_label) : -1
  const drop = original && changed && changedIndex >= 0
    ? 100 * (original.probabilities[original.predicted_index] - changed.probabilities[changedIndex])
    : null

  function submit() {
    if (!pair || !input.premise?.trim() || !input.hypothesis?.trim()) return
    const runs: ComparisonRun[] = [{ role: "original", label: "Oryginalna para", model: pair, input }]
    if (replacement.trim()) {
      runs.push({ role: "replacement", label: "Para po podmianie", model: pair, input: { ...input, premise: replacement } })
    }
    if (baseline) {
      runs.push({ role: "hypothesis", label: "Sama hipoteza", model: baseline, input })
    }
    compare.mutate(runs)
  }

  return (
    <section id="nli-demo" className="mt-4 scroll-mt-4">
      <SectionCard
        featureId="pair_vs_hyponly"
        title={`Porównanie na żywo · ${NLI_DATASETS[dataset]}`}
        description="Wybierz model pary i wczytaj przykład. Jeśli podasz drugą przesłankę, ten sam model oceni obie wersje pary z tą samą hipotezą."
      >
        <fieldset disabled={compare.isPending} className="min-w-0 space-y-4">
          {models.isPending && <p role="status" className="text-sm text-muted-foreground">Ładowanie modeli…</p>}
          {models.isError && <p role="alert" className="text-sm text-destructive">Nie udało się pobrać listy modeli.</p>}
          {models.isSuccess && !pair && <p role="status" className="text-sm text-muted-foreground">Brak lokalnych checkpointów modeli pary dla tego zbioru.</p>}
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="text-sm font-medium">Model pary
              <select className={selectClass} value={pair?.id ?? ""} disabled={!pair}
                onChange={event => { setPairId(event.target.value); compare.reset() }}>
                {!pair && <option value="">Brak dostępnego modelu</option>}
                {pairModels.map(model => <option key={model.id} value={model.id}>{model.title}</option>)}
              </select>
            </label>
            <label className="text-sm font-medium">Model samej hipotezy
              <select className={selectClass} value={baseline?.id ?? ""} disabled={!baselines.length}
                onChange={event => { setBaselineId(event.target.value); compare.reset() }}>
                <option value="">{baselines.length ? "Pomiń porównanie" : "Brak dostępnego modelu"}</option>
                {baselines.map(model => <option key={model.id} value={model.id}>{model.title}</option>)}
              </select>
            </label>
          </div>
          <Button variant="outline" onClick={() => {
            setInput(WALKTHROUGH_EXAMPLES[dataset].input)
            setReplacement(WALKTHROUGH_EXAMPLES[dataset].replacement)
            compare.reset()
          }}>
            Wczytaj przykład z podmianą
          </Button>
          <TextInputs task={dataset} value={input} onChange={value => { setInput(value); compare.reset() }} />
          <label className="block space-y-1.5 text-sm font-medium">
            <span>Przesłanka po podmianie (opcjonalnie)</span>
            <Textarea rows={2} value={replacement}
              onChange={event => { setReplacement(event.target.value); compare.reset() }} />
          </label>
          <div className="flex flex-wrap items-center gap-3">
            <Button disabled={compare.isPending || !pair || !input.premise?.trim() || !input.hypothesis?.trim()} onClick={submit}>
              {compare.isPending && <Loader2Icon className="animate-spin" />}
              Porównaj predykcje
            </Button>
            {compare.isPending && <span role="status" className="text-sm text-muted-foreground">Obliczanie predykcji…</span>}
          </div>
        </fieldset>
        {results && (
          <div className="mt-4 space-y-3">
            <div className={results.length === 3 ? "grid gap-3 lg:grid-cols-3" : "grid gap-3 sm:grid-cols-2"}>
              {results.map(item => <ComparedCard key={item.role} item={item} />)}
            </div>
            {drop !== null && original && (
              <Alert>
                <AlertDescription>
                  Zmiana prawdopodobieństwa pierwotnej klasy „{labelText(original.predicted_label)}” po podmianie{" "}
                  {new Intl.NumberFormat("pl-PL", { signDisplay: "exceptZero", maximumFractionDigits: 1 }).format(-drop)} p.p.
                </AlertDescription>
              </Alert>
            )}
          </div>
        )}
      </SectionCard>
    </section>
  )
}

type Group = "all" | "lower" | "higher"

interface Interval {
  estimate: number
  lower: number
  upper: number
}

interface ArtifactResults {
  id: string
  title: string
  model: string
  confidence_cutoff: number
  groups: {
    group: Group
    n: number
    label_counts: Record<string, number>
    hypothesis_only_accuracy: Interval
    transformer_accuracy: Interval
    mean_signed_drop: Interval
  }[]
  conditions: {
    group: Group
    method: string
    method_seed: number | null
    n: number
    mean_hypothesis_mass: Interval | null
    spearman_signed_drop: Interval | null
  }[]
}

const GROUP_LABELS = { all: "Wszystkie pary", lower: "Niższa pewność", higher: "Wyższa pewność" }
const METHODS = [
  ["ig", "Integrated Gradients"],
  ["grad_x_input", "Gradient × wejście"],
  ["occlusion", "Okluzja"],
  ["lime", "LIME"],
  ["shap", "SHAP"],
  ["attention_rollout", "Attention rollout"],
  ["random", "Ranking losowy"],
] as const
const selectClass = "mt-1 block w-full rounded-md border bg-background px-3 py-2 text-sm"

async function loadArtifactResults(): Promise<ArtifactResults[]> {
  const response = await fetch(`${import.meta.env.BASE_URL}xai-premise-artifacts.json`)
  if (!response.ok) throw new Error("Nie udało się wczytać wyników artefaktów NLI.")
  return response.json()
}

function intervalText(interval: Interval | null, multiplier: number): string {
  if (!interval) return "Brak wyniku"
  const digits = multiplier === 1 ? 2 : 1
  const format = new Intl.NumberFormat("pl-PL", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })
  const number = (value: number) => {
    const scaled = value * multiplier
    return format.format(Math.abs(scaled) < 0.5 * 10 ** -digits ? 0 : scaled)
  }
  return `${number(interval.estimate)} [${number(interval.lower)} do ${number(interval.upper)}]`
}

function SavedArtifactResults({ dataset }: { dataset: ArtifactResults }) {
  const [group, setGroup] = useState<Group>("all")
  const [seed, setSeed] = useState(101)

  const conditions = METHODS.flatMap(([id, title]) => dataset.conditions
    .filter(row => row.group === group && row.method === id && (row.method_seed === null || row.method_seed === seed))
    .map(row => ({ ...row, title })))

  return (
    <div className="space-y-4">
      <Card>
        <CardContent className="space-y-3">
          <p role="status" className="text-sm text-muted-foreground">
            {dataset.model} · {dataset.title} · {dataset.groups.find(row => row.group === "all")?.n} wspólnych par testowych · seed treningu 42
          </p>
          <p className="text-sm text-muted-foreground">
            Dla każdej pary podmieniono przesłankę pięć razy, zachowując hipotezę.
            Mierzymy średni spadek prawdopodobieństwa klasy, którą Transformer przewidział dla oryginalnej pary.
          </p>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Co model przewiduje na podstawie samej hipotezy?</CardTitle>
          <CardDescription>
            Grupę o wyższej pewności wyznacza próg {modelProbability(dataset.confidence_cutoff)}, czyli mediana
            maksymalnego prawdopodobieństwa TF-IDF na tym zbiorze. Accuracy to odsetek poprawnych predykcji. W nawiasach podajemy przedziały bootstrap 95%.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <SimpleTable rows={dataset.groups} columns={[
            { header: "Grupa", cell: row => GROUP_LABELS[row.group] },
            { header: "Pary", cell: row => row.n, numeric: true },
            { header: "Pary neutralne", cell: row => row.label_counts["1"] ?? 0, numeric: true },
            { header: "Accuracy TF-IDF z hipotezy (%)", cell: row => intervalText(row.hypothesis_only_accuracy, 100), numeric: true },
            { header: "Accuracy Transformera z pary (%)", cell: row => intervalText(row.transformer_accuracy, 100), numeric: true },
            { header: "Spadek po podmianie (p.p.)", cell: row => intervalText(row.mean_signed_drop, 100), numeric: true },
          ]} />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Czy wskazania XAI odpowiadają reakcji modelu?</CardTitle>
          <CardDescription>
            Udział hipotezy pokazuje, jaka część ważności słów przypada na hipotezę, licząc wartości bezwzględne.
            Ujemna korelacja oznacza, że większemu udziałowi hipotezy zwykle towarzyszył mniejszy spadek po podmianie. Wartość bliska zeru oznacza słabą zależność.
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="grid items-end gap-3 sm:max-w-lg sm:grid-cols-2">
            <label className="text-sm font-medium">Grupa
              <select className={selectClass} value={group} onChange={event => setGroup(event.target.value as Group)}>
                {Object.entries(GROUP_LABELS).map(([id, title]) => <option key={id} value={id}>{title}</option>)}
              </select>
            </label>
            <label className="text-sm font-medium">Seed LIME, SHAP i rankingu losowego
              <select className={selectClass} value={seed} onChange={event => setSeed(Number(event.target.value))}>
                {[101, 102, 103].map(value => <option key={value}>{value}</option>)}
              </select>
            </label>
          </div>
          <SimpleTable rows={conditions} columns={[
            { header: "Metoda", cell: row => row.title },
            { header: "Pary", cell: row => row.n, numeric: true },
            { header: "Udział hipotezy (%)", cell: row => intervalText(row.mean_hypothesis_mass, 100), numeric: true },
            { header: "Korelacja Spearmana", cell: row => intervalText(row.spearman_signed_drop, 1), numeric: true },
          ]} />
          <p className="text-sm text-muted-foreground">
            Przedziały bootstrap 95% opisują zmienność między parami dla wybranego modelu i zapisanych podmian.
          </p>
        </CardContent>
      </Card>
    </div>
  )
}

export function ArtifactsPage() {
  const [datasetId, setDatasetId] = useState<NliDataset>("snli")
  const live = useFeature("artifacts")?.status === "live"
  const results = useQuery({
    queryKey: ["saved-premise-artifacts"],
    queryFn: loadArtifactResults,
    enabled: live,
    staleTime: Infinity,
  })
  const dataset = results.data?.find(item => item.id === datasetId)
  return (
    <>
      <PageHeader title="Artefakty NLI" featureId="artifacts"
        description="Jak modele korzystają z obu zdań pary w SNLI i CDSC-E." />
      <NliWalkthrough />
      <label className="mb-4 block max-w-xs text-sm font-medium">Zbiór dla tabel i porównania na żywo
        <select className={selectClass} value={datasetId}
          onChange={event => setDatasetId(event.target.value as NliDataset)}>
          {Object.entries(NLI_DATASETS).map(([id, title]) => <option key={id} value={id}>{title}</option>)}
        </select>
      </label>
      <LockedOverlay featureId="artifacts">
        {results.isPending && <p role="status">Ładowanie zapisanych wyników…</p>}
        {results.isError && <p role="alert">Nie udało się wczytać wyników artefaktów NLI.</p>}
        {dataset && <SavedArtifactResults key={datasetId} dataset={dataset} />}
        {results.isSuccess && !dataset && <p role="alert">Brak zapisanych wyników dla wybranego zbioru.</p>}
      </LockedOverlay>
      <NliDemo key={datasetId} dataset={datasetId} />
    </>
  )
}
