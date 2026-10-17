import { useState } from "react"
import { useMutation } from "@tanstack/react-query"
import { Loader2Icon } from "lucide-react"
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"

import { ProbabilityBars } from "@/components/charts"
import { HighlightedText } from "@/components/HighlightedText"
import { PageHeader } from "@/components/Layout"
import { SectionCard } from "@/components/SectionCard"
import { SimpleTable } from "@/components/SimpleTable"
import { fixed } from "@/lib/format"
import { TextInputs } from "@/components/TextInputs"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import type { ModelInput } from "@/lib/api"
import { runModel, type RunResult } from "@/lib/run"
import { EASY_HARD, HYPOTHESIS_SHARE, INTERVENTION_BY_LABEL } from "@/mocks/stages"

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
      title="Para vs tylko hipoteza"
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

export function ArtifactsPage() {
  return (
    <>
      <PageHeader
        title="Artefakty hipotezy w SNLI"
        featureId="artifacts"
        description="Czy wyjaśnienia ujawniają zależność modelu od samej hipotezy? Weryfikacja testem podmiany przesłanki."
      />
      <div className="grid gap-4 lg:grid-cols-2">
        <PairVsHypothesisOnly />
        <SectionCard
          featureId="artifacts"
          title="Udział hipotezy w wyjaśnieniach (M_H)"
          description="Surowy i znormalizowany na długość udział |a_i| słów hipotezy"
        >
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={HYPOTHESIS_SHARE}>
              <CartesianGrid vertical={false} strokeDasharray="3 3" />
              <XAxis dataKey="method" />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Legend />
              <Bar isAnimationActive={false} dataKey="mh" name="M_H" fill="var(--color-chart-2)" radius={4} />
              <Bar isAnimationActive={false} dataKey="normalized" name="M_H znorm." fill="var(--color-chart-4)" radius={4} />
            </BarChart>
          </ResponsiveContainer>
        </SectionCard>
        <SectionCard
          featureId="artifacts"
          title="Test podmiany przesłanki"
          description="Odsetek niezmienionych predykcji po losowej P' i AUROC M_H, osobno dla etykiet"
        >
          <SimpleTable
            rows={INTERVENTION_BY_LABEL}
            columns={[
              { header: "Etykieta", cell: (row) => row.label },
              { header: "Bez zmiany", cell: (row) => fixed(row.unchanged), numeric: true },
              { header: "AUROC M_H", cell: (row) => fixed(row.auroc), numeric: true },
            ]}
          />
        </SectionCard>
        <SectionCard
          featureId="artifacts"
          title="Przykłady łatwe vs trudne"
          description="Podział wg pewności modelu tylko na hipotezie"
        >
          <SimpleTable
            rows={EASY_HARD}
            columns={[
              { header: "Grupa", cell: (row) => row.group },
              { header: "Trafność", cell: (row) => fixed(row.accuracy), numeric: true },
              { header: "M_H", cell: (row) => fixed(row.mh), numeric: true },
            ]}
          />
        </SectionCard>
      </div>
    </>
  )
}
