import { useTourDemo } from "@/lib/tour-demo"
import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Loader2Icon } from 'lucide-react'

import { ComparisonResults } from '@/components/ComparisonResults'
import { InfoPopover } from '@/components/InfoPopover'
import { PageHeader } from '@/components/Layout'
import { LockedOverlay } from '@/components/LockedOverlay'
import { OptionSelect } from '@/components/OptionSelect'
import { TextInputs } from '@/components/TextInputs'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { Checkbox } from '@/components/ui/checkbox'
import { api, type DatasetInfo, type MethodInfo, type ModelInfo, type ModelInput, type RemovalStrategy } from '@/lib/api'
import { comparisonKey, comparisonMatches, defaultComparisonMethods, REMOVAL_LABELS } from '@/lib/comparison'
import { modelsForDataset } from '@/lib/datasets'
import { useCapabilities, useDatasets, useExamples, useFeature, useMethods, useModels } from '@/lib/queries'

const usable = (model: ModelInfo) => model.status === 'live' && model.available

export function MethodComparisonPage() {
  const datasets = useDatasets()
  const models = useModels()
  const methods = useMethods()
  const capabilities = useCapabilities()
  const [chosenDataset,setChosenDataset] = useState<string>('sst2')
  const dataset = datasets.data?.find(item => item.id === chosenDataset) ?? datasets.data?.[0]
  const error = [datasets,models,methods,capabilities].find(query => query.isError)?.error
  return <>
    <PageHeader title="Porównanie metod" featureId="method_comparison"
      description="Rzeczywiste wyjaśnienia tego samego przykładu, modelu i przewidzianej klasy." />
    {error && <Alert variant="destructive"><AlertDescription>{error.message}</AlertDescription></Alert>}
    {!error && (!dataset || !models.data || !methods.data) && <p>Ładowanie modeli i metod…</p>}
    {dataset && models.data && methods.data && <LockedOverlay featureId="method_comparison">
      <div className="mb-4"><OptionSelect label="Dataset" value={dataset.id} onChange={setChosenDataset}
        options={(datasets.data ?? []).map(item => ({value:item.id,label:`${item.title} (${item.language.toUpperCase()})`}))} /></div>
      <DatasetComparison key={dataset.id} dataset={dataset} models={models.data} methods={methods.data} />
    </LockedOverlay>}
  </>
}

function DatasetComparison({dataset,models,methods}: {dataset:DatasetInfo; models:ModelInfo[]; methods:MethodInfo[]}) {
  const [chosenModel,setChosenModel] = useState<string | null>(null)
  const choices = modelsForDataset(models,dataset.id)
  const model = choices.find(item => item.id === chosenModel)
    ?? choices.find(item => usable(item) && ['distilbert','herbert'].includes(item.family))
    ?? choices.find(usable) ?? choices[0]
  return <>
    <div className="mb-4"><OptionSelect label="Model" value={model?.id ?? ''} onChange={setChosenModel}
      options={choices.map(item => ({value:item.id,label:item.title,disabled:!usable(item),suffix:!item.available ? 'brak checkpointu' : undefined}))} /></div>
    {model && usable(model) ? <ComparisonWorkbench key={model.id} dataset={dataset} model={model} methods={methods} />
      : <p>Brak dostępnego modelu dla tego zbioru. {model?.train_hint}</p>}
  </>
}

function ComparisonWorkbench({dataset,model,methods}: {dataset:DatasetInfo;model:ModelInfo;methods:MethodInfo[]}) {
  const liveMethods = methods.filter(method => method.status === 'live' && method.families.includes(model.family))
  const [selected,setSelected] = useState(() => defaultComparisonMethods(liveMethods.map(method=>method.id)))
  const [input,setInput] = useState<ModelInput>({})
  const [wantFaithfulness,setWantFaithfulness] = useState(true)
  const [removal, setRemoval] = useState<RemovalStrategy>('delete')
  const canEvaluate = useFeature('faithfulness_preview')?.status === 'live'
  const includeFaithfulness = canEvaluate && wantFaithfulness
  const key = comparisonKey(model.id,input,selected,includeFaithfulness,removal)
  const run = useMutation({mutationFn:(args:{input:ModelInput;methods:string[];includeFaithfulness:boolean;removal:RemovalStrategy;key:string}) =>
    api.compare(model.id,args.input,args.methods,args.includeFaithfulness,args.removal)})
  const { data: examples } = useExamples()
  const example = examples?.[dataset.id]?.[0]
  const quickMethods = defaultComparisonMethods(liveMethods
    .filter(method => method.id !== "lime" && method.id !== "shap").map(method => method.id)).slice(0, 2)
  useTourDemo("comparison-methods", Boolean(example && quickMethods.length && !run.isPending), () => {
    if (!example) return
    const demoInput = typeof example === "string" ? { text: example } : example
    setInput(demoInput)
    setSelected(quickMethods)
    run.mutate({
      input: demoInput, methods: quickMethods, includeFaithfulness, removal,
      key: comparisonKey(model.id, demoInput, quickMethods, includeFaithfulness, removal),
    })
  })
  const current = run.data && run.variables?.key === key
    && comparisonMatches(run.data,model.id,input,selected,includeFaithfulness,removal)
  return <div className="space-y-5">
    <Card><CardContent>
      <fieldset disabled={run.isPending} className="space-y-4 disabled:opacity-70">
        <fieldset data-tour-target="comparison-methods">
          <legend className="mb-3 text-sm font-medium">
            <span className="inline-flex items-center gap-1">
              Metody do porównania
              <InfoPopover label="Informacje o metodach">
                <p>Domyślnie wybrane są szybsze metody. LIME i SHAP mogą liczyć dłużej.</p>
                <p>IG używa 50 kroków, LIME 500 perturbacji, a SHAP ma budżet 2049 ocen. Metody losowe używają seeda 101.</p>
              </InfoPopover>
            </span>
          </legend>
          <div className="flex flex-wrap gap-x-5 gap-y-3">
            {liveMethods.map(method => <label key={method.id} className="flex items-center gap-2 text-sm">
              <Checkbox checked={selected.includes(method.id)} onChange={event => {
                setSelected(previous => event.target.checked ? [...previous,method.id] : previous.filter(id=>id!==method.id));run.reset()
              }} />{method.title}
            </label>)}
          </div>
        </fieldset>
        <section aria-labelledby="comparison-faithfulness-heading" className="space-y-3 border-t pt-4">
          <div className="space-y-1">
            <h3 id="comparison-faithfulness-heading" className="text-sm font-medium">Ocena wierności (comp/suff)</h3>
            <p className="text-sm text-muted-foreground">
              Sprawdź, jak zmienia się predykcja po usunięciu lub pozostawieniu słów wskazanych przez każdą wybraną metodę.
            </p>
          </div>
          <label className="flex items-center gap-2 text-sm"><Checkbox checked={includeFaithfulness} disabled={!canEvaluate}
            onChange={event=>{setWantFaithfulness(event.target.checked);run.reset()}} />Oblicz metryki dla tego przykładu</label>
          {includeFaithfulness && (model.family === 'tfidf' ?
            <p className="text-sm text-muted-foreground">Dla TF-IDF dostępne jest usuwanie słów.</p> :
            <OptionSelect label="Strategia oceny comp/suff" value={removal} options={[
              {value:'delete', label:REMOVAL_LABELS.delete}, {value:'mask', label:REMOVAL_LABELS.mask},
            ]} onChange={value=>{setRemoval(value === 'mask' ? 'mask' : 'delete');run.reset()}} />)}
        </section>
        <TextInputs task={dataset.id} value={input} onChange={value=>{setInput(value);run.reset()}}
          premiseHint={model.hypothesis_only ? 'Ten model widzi tylko hipotezę.' : undefined} />
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
          <Button disabled={!selected.length || run.isPending} onClick={()=>run.mutate({input:{...input},methods:[...selected],includeFaithfulness,removal,key})}>
            {run.isPending && <Loader2Icon className="animate-spin" />}Porównaj metody
          </Button>
          {run.isPending && <p role="status" className="text-sm">Obliczanie wybranych metod dla jednego przykładu. Wyniki pojawią się po zakończeniu porównania.</p>}
        </div>
      </fieldset>
    </CardContent></Card>
    {run.isError && <Alert data-tour-target="comparison-result" variant="destructive"><AlertDescription>{run.error.message}</AlertDescription></Alert>}
    {run.isSuccess && run.variables?.key === key && !current && <Alert variant="destructive"><AlertDescription>Odpowiedź nie pasuje do wybranego modelu lub wejścia. Uruchom porównanie ponownie.</AlertDescription></Alert>}
    {current && run.data && <div data-tour-target="comparison-result">
      <ComparisonResults result={run.data} methods={methods} hypothesisOnly={model.hypothesis_only} />
    </div>}
  </div>
}
