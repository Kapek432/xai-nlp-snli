import { useTourDemo } from "@/lib/tour-demo"
import { useState } from "react"
import { useMutation } from "@tanstack/react-query"
import { Loader2Icon } from "lucide-react"

import { PageHeader } from "@/components/Layout"
import { OptionSelect, type Option } from "@/components/OptionSelect"
import { ResultPanel } from "@/components/ResultPanel"
import { StageBadge } from "@/components/StageBadge"
import { TextInputs } from "@/components/TextInputs"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Card, CardContent } from "@/components/ui/card"
import { Label } from "@/components/ui/label"
import { Slider } from "@/components/ui/slider"
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs"
import type { DatasetInfo, Language, MethodInfo, ModelInfo, ModelInput, TaskType } from "@/lib/api"
import { datasetsFor, modelsForDataset, predictionMatchesModel } from "@/lib/datasets"
import { useDatasets, useExamples, useMethods, useModels } from "@/lib/queries"
import { runModel } from "@/lib/run"

const isUsable = (model: ModelInfo) => model.status === "live" && model.available

function modelOptions(models: ModelInfo[]): Option[] {
  return models.map((model) => ({
    value: model.id, label: model.title, disabled: !isUsable(model),
    suffix: model.status === "locked" ? <StageBadge stage={model.stage} status="locked" />
      : !model.available ? <span className="text-xs text-destructive">brak checkpointu</span> : undefined,
  }))
}

function methodOptions(methods: MethodInfo[]): Option[] {
  return methods.map((method) => ({
    value: method.id, label: method.title, disabled: method.status !== "live",
    suffix: method.status === "locked" ? <StageBadge stage={method.stage} status="locked" /> : undefined,
  }))
}

export function ExplorerPage() {
  const { data: datasets = [], isError, error } = useDatasets()
  const [language, setLanguage] = useState<Language>("en")
  const [taskType, setTaskType] = useState<TaskType>("sentiment")
  const [chosenDataset, setChosenDataset] = useState<string | null>(null)
  const choices = datasetsFor(datasets, language, taskType)
  const dataset = choices.find(item => item.id === chosenDataset) ?? choices[0]
  return (
    <>
      <PageHeader title="Eksplorator" featureId="explorer"
        description="Wybierz język danych, zadanie, dataset, model i metodę wyjaśnienia." />
      <div className="mb-4 flex flex-wrap gap-4">
        <Tabs className="gap-1.5" value={language} onValueChange={value => { setLanguage(value as Language); setChosenDataset(null) }}>
          <Label asChild><span id="explorer-language-label">Język</span></Label>
          <TabsList aria-labelledby="explorer-language-label">
            <TabsTrigger value="en">Angielski</TabsTrigger>
            <TabsTrigger value="pl">Polski</TabsTrigger>
          </TabsList>
        </Tabs>
        <Tabs className="gap-1.5" value={taskType} onValueChange={value => { setTaskType(value as TaskType); setChosenDataset(null) }}>
          <Label asChild><span id="explorer-task-label">Zadanie</span></Label>
          <TabsList aria-labelledby="explorer-task-label">
            <TabsTrigger value="sentiment">Sentyment</TabsTrigger>
            <TabsTrigger value="nli">NLI</TabsTrigger>
          </TabsList>
        </Tabs>
        <OptionSelect label="Dataset" value={dataset?.id ?? ""}
          options={choices.map(d => ({ value: d.id, label: d.title }))}
          onChange={setChosenDataset} />
      </div>
      {isError && <Alert variant="destructive"><AlertDescription>{error.message}</AlertDescription></Alert>}
      {dataset && <DatasetExplorer key={dataset.id} dataset={dataset} />}
    </>
  )
}

function DatasetExplorer({ dataset }: { dataset: DatasetInfo }) {
  const { data: models = [], isError, error, refetch } = useModels()
  const [chosenModelId, setChosenModelId] = useState<string | null>(null)
  const taskModels = modelsForDataset(models, dataset.id)
  const model = taskModels.find(item => item.id === chosenModelId) ?? taskModels.find(isUsable) ?? taskModels[0] ?? null
  if (isError) return <Alert variant="destructive"><AlertDescription>{error.message}</AlertDescription></Alert>
  return (
    <>
      <div className="mb-4 flex flex-wrap items-end gap-3">
        <div className="min-w-0 flex-1 basis-64"><OptionSelect label="Model" value={model?.id ?? ""}
          options={modelOptions(taskModels)} onChange={setChosenModelId} /></div>
        <Button variant="outline" onClick={() => void refetch()}>Odśwież modele</Button>
      </div>
      {/* Unmounting the workbench drops input, method and pending results on context changes. */}
      <ModelWorkbench key={model?.id ?? "empty"} dataset={dataset} model={model} />
    </>
  )
}

function ModelWorkbench({ dataset, model }: { dataset: DatasetInfo; model: ModelInfo | null }) {
  const { data: methods = [] } = useMethods()
  const [chosenMethodId, setChosenMethodId] = useState<string | null>(null)
  const [input, setInput] = useState<ModelInput>({})
  const [topK, setTopK] = useState(12)
  const run = useMutation({
    mutationFn: (args: { modelId: string; method: string | null; input: ModelInput }) =>
      runModel(args.modelId, args.input, args.method, topK),
  })
  const { data: examples } = useExamples()
  const example = examples?.[dataset.id]?.[0]
  const modelMethods = methods.filter(method => model && method.families.includes(model.family))
  const liveMethods = modelMethods.filter(method => method.status === "live")
  const method = liveMethods.find(item => item.id === chosenMethodId) ?? liveMethods[0] ?? null
  useTourDemo("explorer-example", Boolean(model && isUsable(model) && example && !run.isPending), () => {
    if (!model || !example) return
    const demoInput = typeof example === "string" ? { text: example } : example
    setInput(demoInput)
    run.mutate({ modelId: model.id, method: method?.id ?? null, input: demoInput })
  })

  const lockedFeature = liveMethods.length ? null :
    [...modelMethods].sort((a, b) => a.stage - b.stage)[0]?.feature ?? null
  const currentResult = run.data && model && predictionMatchesModel(run.data.prediction, model)
    && run.variables?.method === (method?.id ?? null)
  return (
    <>
      <Card className="mb-6"><CardContent className="space-y-5">
        {(!model || !isUsable(model)) && <p className="text-sm text-muted-foreground">
          Brak dostępnego modelu dla {dataset.title}. {model?.train_hint}
        </p>}
        <div className="grid gap-4 md:grid-cols-2">
          <OptionSelect label="Metoda wyjaśnienia" value={method?.id ?? ""}
            options={methodOptions(modelMethods)} onChange={value => { setChosenMethodId(value); run.reset() }}
            placeholder="Tylko predykcja - brak dostępnej metody" />
          <div className="flex flex-col gap-3"><Label>Top-k cech: {topK}</Label>
            <Slider min={5} max={30} step={1} value={[topK]} onValueChange={([value]) => setTopK(value)} disabled={!method} />
          </div>
        </div>
        {(method?.id === "lime" || method?.id === "shap") && <p className="text-sm text-muted-foreground" role="status">
          Obliczenie tej metody może potrwać dłużej.
        </p>}
        <div data-tour-target="explorer-example" className="space-y-5">
          <TextInputs task={dataset.id} value={input} onChange={setInput}
            premiseHint={model?.hypothesis_only ? "Ten model widzi tylko hipotezę." : undefined} />
          <Button disabled={!model || !isUsable(model) || run.isPending}
            onClick={() => model && run.mutate({ modelId: model.id, method: method?.id ?? null, input: { ...input } })}>
            {run.isPending && <Loader2Icon className="animate-spin" />} Wyjaśnij
          </Button>
        </div>
      </CardContent></Card>
      {run.isError && <Alert data-tour-target="explorer-result" variant="destructive" className="mb-4">
        <AlertTitle>Nie udało się</AlertTitle><AlertDescription>{run.error.message}</AlertDescription>
      </Alert>}
      {currentResult && run.data && run.variables && <div data-tour-target="explorer-result">
        <ResultPanel result={run.data} input={run.variables.input}
          hypothesisOnly={Boolean(model?.hypothesis_only)} lockedExplanationFeature={lockedFeature} />
      </div>}
    </>
  )
}
