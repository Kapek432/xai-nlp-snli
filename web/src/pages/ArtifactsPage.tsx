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
import { modelProbability } from "@/lib/format"
import { useFeature } from "@/lib/queries"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import type { ModelInput } from "@/lib/api"
import { runModel, type RunResult } from "@/lib/run"

const COMPARED = [
  { id: "tfidf_snli_pair", title: "TF-IDF + LR (para)", method: "linear_weights" },
  { id: "tfidf_snli_hypothesis", title: "TF-IDF + LR (tylko hipoteza)", method: "linear_weights" },
  { id: "bilstm_snli", title: "BiLSTM (para)", method: null },
] as const

interface Compared {
  title: string
  result: RunResult | null
  error: string | null
}

async function compareModels(input: ModelInput): Promise<Compared[]> {
  const settled = await Promise.allSettled(
    COMPARED.map((model) => runModel(model.id, input, model.method, 8)),
  )
  return settled.map((outcome, index) => ({
    title: COMPARED[index].title,
    result: outcome.status === "fulfilled" ? outcome.value : null,
    error: outcome.status === "rejected" ? String(outcome.reason?.message ?? outcome.reason) : null,
  }))
}

function ComparedCard({ item, input }: { item: Compared; input: ModelInput }) {
  return (
    <div className="rounded-lg border p-4">
      <p className="text-sm font-medium">{item.title}</p>
      {item.error && <p className="mt-2 text-sm text-destructive">{item.error}</p>}
      {item.result && (
        <>
          <p className="mt-1 font-heading text-xl font-semibold">
            {item.result.prediction.predicted_label}
          </p>
          <div className="my-3">
            <ProbabilityBars prediction={item.result.prediction} />
          </div>
          {item.result.explanation && (
            <HighlightedText
              text={input.hypothesis ?? ""}
              attributions={item.result.explanation.attributions}
              segment="hypothesis"
            />
          )}
        </>
      )}
    </div>
  )
}

function PairVsHypothesisOnly() {
  const [input, setInput] = useState<ModelInput>({})
  const compare = useMutation({ mutationFn: compareModels })
  const results = compare.data
  const pair = results?.[0].result?.prediction.predicted_label
  const hypOnly = results?.[1].result?.prediction.predicted_label

  return (
    <SectionCard
      featureId="pair_vs_hyponly"
      title="Przykład SNLI na żywo"
      description="Porównanie predykcji dwóch osobno wytrenowanych modeli. Ich zgodność nie rozstrzyga, czy model pary korzysta z przesłanki."
    >
      <div className="space-y-4">
        <TextInputs task="snli" value={input} onChange={setInput} />
        <Button
          disabled={compare.isPending || !input.premise || !input.hypothesis}
          onClick={() => compare.mutate(input)}
        >
          {compare.isPending && <Loader2Icon className="animate-spin" />}
          Porównaj
        </Button>
        {results && compare.variables && (
          <>
            <div className="grid gap-3 md:grid-cols-3">
              {results.map((item) => (
                <ComparedCard key={item.title} item={item} input={compare.variables} />
              ))}
            </div>
            {pair && hypOnly && (
              <Alert>
                <AlertDescription>
                  {pair === hypOnly
                    ? `Oba modele TF-IDF przewidują "${pair}".`
                    : `Model pary przewiduje "${pair}", a model tylko na hipotezie "${hypOnly}".`}
                  {" Zależność modelu pary od przesłanki wymaga osobnego testu podmiany przesłanki w tym samym modelu."}
                </AlertDescription>
              </Alert>
            )}
          </>
        )}
      </div>
    </SectionCard>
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

function SavedArtifactResults({ datasets }: { datasets: ArtifactResults[] }) {
  const [datasetId, setDatasetId] = useState("snli")
  const [group, setGroup] = useState<Group>("all")
  const [seed, setSeed] = useState(101)
  const dataset = datasets.find(item => item.id === datasetId)
  if (!dataset) return <p role="alert">Brak zapisanych wyników dla wybranego zbioru.</p>

  const conditions = METHODS.flatMap(([id, title]) => dataset.conditions
    .filter(row => row.group === group && row.method === id && (row.method_seed === null || row.method_seed === seed))
    .map(row => ({ ...row, title })))

  return (
    <div className="space-y-4">
      <Card>
        <CardContent className="space-y-3">
          <label className="block text-sm font-medium sm:max-w-48">Zbiór
            <select className={selectClass} value={datasetId} onChange={event => setDatasetId(event.target.value)}>
              {datasets.map(item => <option key={item.id} value={item.id}>{item.title}</option>)}
            </select>
          </label>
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
          <CardTitle>Wyniki według pewności modelu widzącego tylko hipotezę</CardTitle>
          <CardDescription>
            Grupę o wyższej pewności wyznacza próg {modelProbability(dataset.confidence_cutoff)}, czyli mediana
            maksymalnego prawdopodobieństwa TF-IDF na tym zbiorze. W nawiasach są przedziały bootstrap 95%.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <SimpleTable rows={dataset.groups} columns={[
            { header: "Grupa", cell: row => GROUP_LABELS[row.group] },
            { header: "Pary", cell: row => row.n, numeric: true },
            { header: "Pary neutralne", cell: row => row.label_counts["1"] ?? 0, numeric: true },
            { header: "Trafność TF-IDF (%)", cell: row => intervalText(row.hypothesis_only_accuracy, 100), numeric: true },
            { header: "Trafność Transformera (%)", cell: row => intervalText(row.transformer_accuracy, 100), numeric: true },
            { header: "Spadek po podmianie (p.p.)", cell: row => intervalText(row.mean_signed_drop, 100), numeric: true },
          ]} />
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Atrybucje hipotezy a spadek po podmianie</CardTitle>
          <CardDescription>
            Udział hipotezy to odsetek bezwzględnej masy atrybucji przypisany jej słowom.
            Ujemna korelacja Spearmana oznacza, że większy udział zwykle towarzyszył mniejszemu spadkowi po podmianie.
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
  const live = useFeature("artifacts")?.status === "live"
  const results = useQuery({
    queryKey: ["saved-premise-artifacts"],
    queryFn: loadArtifactResults,
    enabled: live,
    staleTime: Infinity,
  })
  return (
    <>
      <PageHeader title="Artefakty NLI" featureId="artifacts"
        description="Udział hipotezy w wyjaśnieniu i reakcja modelu na podmianę przesłanki w SNLI i CDSC-E." />
      <LockedOverlay featureId="artifacts">
        {results.isPending && <p role="status">Ładowanie zapisanych wyników…</p>}
        {results.isError && <p role="alert">Nie udało się wczytać wyników artefaktów NLI.</p>}
        {results.data && <SavedArtifactResults datasets={results.data} />}
      </LockedOverlay>
      <PairVsHypothesisOnly />
    </>
  )
}
