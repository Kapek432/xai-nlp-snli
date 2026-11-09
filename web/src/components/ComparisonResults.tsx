import { HighlightedText } from '@/components/HighlightedText'
import { AttributionChart, ProbabilityBars } from '@/components/charts'
import { SimpleTable } from '@/components/SimpleTable'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import type { ComparisonResult, ExplanationOut, MethodInfo, Segment } from '@/lib/api'
import { comparisonBudget, REMOVAL_LABELS, visibleComparisonText } from '@/lib/comparison'
import { labelText } from '@/lib/datasets'
import { attributionScale, explanationLegend } from '@/lib/explanation-style'
import { fixed } from '@/lib/format'

function ComparisonText({text, segment, explanation, truncated}: {
  text: string; segment: Segment; explanation: ExplanationOut; truncated: boolean
}) {
  const {visible,hidden} = visibleComparisonText(text,explanation.attributions,segment ?? 'text',truncated)
  return <div className="break-words">
    <HighlightedText text={visible} attributions={explanation.attributions} segment={segment} method={explanation.method} />
    {hidden && <p className="whitespace-pre-wrap text-muted-foreground line-through" title="Tekst poza pełnymi słowami objętymi wyjaśnieniem po obcięciu">{hidden}</p>}
  </div>
}

export function ComparisonResults({result, methods, hypothesisOnly}: {
  result: ComparisonResult; methods: MethodInfo[]; hypothesisOnly: boolean
}) {
  const title = (method: string) => methods.find(item => item.id === method)?.title ?? method
  const truncated = Boolean(result.prediction.input_coverage?.truncated)
  const points = result.methods.flatMap(row => row.faithfulness.map(point => ({...point,method:title(row.method)})))
  return <div className="space-y-5">
    <Card><CardHeader>
      <CardTitle>Wspólna klasa: {labelText(result.prediction.predicted_label)}</CardTitle>
      <CardDescription>Wspólny model i wejście; wszystkie metody wyjaśniają tę samą klasę. To porównanie jednego przykładu.</CardDescription>
    </CardHeader><CardContent className="space-y-3">
      <ProbabilityBars prediction={result.prediction} />
      {truncated && <p role="status" className="rounded border p-3 text-sm">
        Model zachował {result.prediction.input_coverage?.retained_tokens} z {result.prediction.input_coverage?.total_tokens} tokenów.
        Przekreślenie oznacza tekst poza pełnymi słowami objętymi wyjaśnieniem po obcięciu.
      </p>}
      <p className="text-sm text-muted-foreground">Kolory są normalizowane osobno dla każdej metody. Liczb ważności z różnych metod nie należy porównywać bezpośrednio.</p>
      <details className="text-sm"><summary>Pochodzenie modelu</summary>
        <p className="break-all text-muted-foreground">{result.prediction.model_id} · {result.prediction.run_id ?? 'brak identyfikatora treningu'}</p>
      </details>
    </CardContent></Card>
    <div className="grid gap-4 lg:grid-cols-2">
      {result.methods.map(row => <Card key={row.method} className="min-w-0">
        <CardHeader><CardTitle>{title(row.method)}</CardTitle>
          <CardDescription>{row.explanation ? comparisonBudget(row.explanation.parameters ?? {}) : 'Obliczenie nie powiodło się'} · {fixed(row.explanation_seconds,2)} s</CardDescription>
        </CardHeader><CardContent className="space-y-3">
          {row.error && <Alert variant="destructive"><AlertDescription>{row.error}</AlertDescription></Alert>}
          {row.explanation && <>
            <p className="text-xs text-muted-foreground">{explanationLegend(row.method)}</p>
            {row.explanation.attributions.some(item=>item.kind === 'feature') && <div>
              <p className="text-xs text-muted-foreground">Do 12 najsilniejszych cech, w tym n-gramy</p>
              <AttributionChart attributions={row.explanation.attributions.slice(0,12)} method={row.method}
                maxAbs={attributionScale(row.explanation.attributions)} />
            </div>}
            {result.prediction.task_type === 'sentiment' ?
              <ComparisonText text={result.input.text ?? ''} segment="text" explanation={row.explanation} truncated={truncated} /> :
              <div className="space-y-3">
                <div><p className="text-xs font-medium">Przesłanka {hypothesisOnly && '(model jej nie widzi)'}</p>
                  {hypothesisOnly ? <p className="text-muted-foreground">{result.input.premise}</p> :
                    <ComparisonText text={result.input.premise ?? ''} segment="premise" explanation={row.explanation} truncated={truncated} />}
                </div>
                <div><p className="text-xs font-medium">Hipoteza</p>
                  <ComparisonText text={result.input.hypothesis ?? ''} segment="hypothesis" explanation={row.explanation} truncated={truncated} />
                </div>
              </div>}
          </>}
          {row.faithfulness_error && <p className="text-sm text-muted-foreground">{row.faithfulness_error}</p>}
        </CardContent>
      </Card>)}
    </div>
    {result.include_faithfulness && <Card><CardHeader>
      <CardTitle>Comprehensiveness i sufficiency</CardTitle>
      <CardDescription>{REMOVAL_LABELS[result.removal ?? 'delete']} · jeden przykład · k = 1/5/10/20/50%</CardDescription>
    </CardHeader><CardContent className="space-y-3">
      <p className="text-sm text-muted-foreground">Comp mierzy spadek prawdopodobieństwa po wyłączeniu wybranych słów, a suff po wyłączeniu pozostałych słów. Większe comp i mniejsze suff są pożądane. Ranking uwzględnia znak atrybucji. Przy krótkim tekście różne progi k mogą wskazać te same słowa.</p>
      {points.length ? <SimpleTable rows={points} columns={[
        {header:'Metoda',cell:p=>p.method},
        {header:'k (%)',cell:p=>p.k_percent,numeric:true},
        {header:'Wybrane słowa',cell:p=>`${p.selected_n}/${p.visible_n}`},
        {header:'comp',cell:p=>fixed(p.comprehensiveness,4),numeric:true},
        {header:'suff',cell:p=>fixed(p.sufficiency,4),numeric:true},
      ]} /> : <p>Brak obliczonych metryk dla wybranych metod.</p>}
    </CardContent></Card>}
  </div>
}
