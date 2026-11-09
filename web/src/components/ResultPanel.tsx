import { AttributionChart, ProbabilityBars } from "@/components/charts"
import { HighlightedText } from "@/components/HighlightedText"
import { LockedOverlay, SampleDataNote } from "@/components/LockedOverlay"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import type { ModelInput } from "@/lib/api"
import type { RunResult } from "@/lib/run"
import { explanationLegend } from "@/lib/explanation-style"
import { labelText } from "@/lib/datasets"
import { SAMPLE_ATTRIBUTIONS, SAMPLE_SENTENCE } from "@/mocks/attributions"

interface ResultPanelProps {
  result: RunResult
  input: ModelInput
  hypothesisOnly: boolean
  /** Feature to show as locked when the chosen model has no live explanation method. */
  lockedExplanationFeature: string | null
}

function Highlights({ result, input, hypothesisOnly }: Omit<ResultPanelProps, "lockedExplanationFeature">) {
  const attributions = result.explanation?.attributions ?? []
  if (result.prediction.task_type === "sentiment") {
    return <HighlightedText text={input.text ?? ""} attributions={attributions} segment="text" method={result.explanation?.method} />
  }
  return (
    <div className="space-y-3">
      <div>
        <p className="text-xs font-medium text-muted-foreground">
          Przesłanka {hypothesisOnly && "(model jej nie widzi)"}
        </p>
        {hypothesisOnly ? (
          <p className="leading-8 text-muted-foreground">{input.premise || "-"}</p>
        ) : (
          <HighlightedText text={input.premise ?? ""} attributions={attributions} method={result.explanation?.method} segment="premise" />
        )}
      </div>
      <div>
        <p className="text-xs font-medium text-muted-foreground">Hipoteza</p>
        <HighlightedText
          text={input.hypothesis ?? ""}
          attributions={attributions}
          method={result.explanation?.method}
          segment="hypothesis"
        />
      </div>
    </div>
  )
}

function LockedExplanation({ featureId }: { featureId: string }) {
  return (
    <LockedOverlay featureId={featureId}>
      <Card>
        <CardHeader>
          <CardTitle>Wyjaśnienie</CardTitle>
        </CardHeader>
        <CardContent>
          <SampleDataNote />
          <HighlightedText text={SAMPLE_SENTENCE} attributions={SAMPLE_ATTRIBUTIONS} segment="text" />
          <AttributionChart attributions={SAMPLE_ATTRIBUTIONS} />
        </CardContent>
      </Card>
    </LockedOverlay>
  )
}

export function ResultPanel({ result, input, hypothesisOnly, lockedExplanationFeature }: ResultPanelProps) {
  const { prediction, explanation } = result
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardDescription>Predykcja modelu dla tego wejścia</CardDescription>
          <CardTitle className="text-2xl">{labelText(prediction.predicted_label)}</CardTitle>
        </CardHeader>
        <CardContent className="space-y-5">
          <ProbabilityBars prediction={prediction} />
          {prediction.run_id && <details className="text-xs text-muted-foreground">
            <summary>Identyfikator treningu</summary>
            <p className="break-all">{prediction.run_id}</p>
          </details>}
          {prediction.input_coverage?.truncated && <p className="rounded-md border p-3 text-sm" role="status">
            Wejście zostało obcięte. Model widział {prediction.input_coverage.retained_tokens} z {prediction.input_coverage.total_tokens} tokenów.
            Predykcja dotyczy fragmentu wejścia mieszczącego się w limicie modelu.
          </p>}
          {explanation && (
            <div>
              <p className="mb-1 text-sm font-medium">
                {explanation.attributions.some(a => a.kind === "feature")
                  ? "Podświetlenie cech unigramowych" : "Podświetlenie słów"}
              </p>
              <p className="mb-2 text-xs text-muted-foreground">
                {explanationLegend(explanation.method)} Intensywność odnosi się do najsilniejszej atrybucji w tym wyjaśnieniu.
                {explanation.attributions.some(a => a.kind === "feature") &&
                  " N-gramy są tylko na wykresie. Wynik TF-IDF dotyczy całej cechy, a nie pojedynczego wystąpienia słowa. Wszystkie jej wystąpienia mają ten sam kolor."}
              </p>
              <Highlights result={result} input={input} hypothesisOnly={hypothesisOnly} />
            </div>
          )}
        </CardContent>
      </Card>
      {explanation ? (
        <Card>
          <CardHeader>
            <CardTitle>Najważniejsze cechy</CardTitle>
            <CardDescription>Atrybucje metody: {explanation.method}</CardDescription>
          </CardHeader>
          <CardContent>
            {explanation.attributions.length ? (
              <AttributionChart attributions={explanation.attributions} method={explanation.method} />
            ) : (
              <p className="text-sm text-muted-foreground">Brak aktywnych cech dla tego wejścia.</p>
            )}
          </CardContent>
        </Card>
      ) : (
        lockedExplanationFeature && <LockedExplanation featureId={lockedExplanationFeature} />
      )}
    </div>
  )
}
