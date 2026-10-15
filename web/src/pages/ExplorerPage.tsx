import { useMemo, useState } from "react"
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
import type { MethodInfo, ModelInfo, ModelInput, Task } from "@/lib/api"
import { useMethods, useModels } from "@/lib/queries"
import { runModel } from "@/lib/run"

const TASK_LABELS: Record<Task, string> = { sst2: "Sentyment (SST-2)", snli: "NLI (SNLI)" }

const isUsable = (model: ModelInfo) => model.status === "live" && model.available

function modelOptions(models: ModelInfo[]): Option[] {
  return models.map((model) => ({
    value: model.id,
    label: model.title,
    disabled: !isUsable(model),
    suffix:
      model.status === "locked" ? (
        <StageBadge stage={model.stage} status="locked" />
      ) : !model.available ? (
        <span className="text-xs text-destructive">brak checkpointu</span>
      ) : undefined,
  }))
}

function methodOptions(methods: MethodInfo[]): Option[] {
  return methods.map((method) => ({
    value: method.id,
    label: method.title,
    disabled: method.status !== "live",
    suffix:
      method.status === "locked" ? <StageBadge stage={method.stage} status="locked" /> : undefined,
  }))
}

function earliestLocked(methods: MethodInfo[]): string | null {
  const locked = methods.filter((method) => method.status === "locked")
  locked.sort((a, b) => a.stage - b.stage)
  return locked[0]?.feature ?? null
}

export function ExplorerPage() {
  const { data: models = [] } = useModels()
  const { data: methods = [] } = useMethods()
  const [task, setTask] = useState<Task>("sst2")
  const [chosenModelId, setChosenModelId] = useState<string | null>(null)
  const [chosenMethodId, setChosenMethodId] = useState<string | null>(null)
  const [input, setInput] = useState<ModelInput>({})
  const [topK, setTopK] = useState(12)
  const run = useMutation({
    mutationFn: (args: { modelId: string; method: string | null; input: ModelInput }) =>
      runModel(args.modelId, args.input, args.method, topK),
  })

  const taskModels = useMemo(() => models.filter((model) => model.task === task), [models, task])
  const model =
    taskModels.find((item) => item.id === chosenModelId) ?? taskModels.find(isUsable) ?? null
  const modelMethods = methods.filter((method) => model && method.families.includes(model.family))
  const liveMethods = modelMethods.filter((method) => method.status === "live")
  const method = liveMethods.find((item) => item.id === chosenMethodId) ?? liveMethods[0] ?? null
  const lockedExplanationFeature = liveMethods.length ? null : earliestLocked(modelMethods)

  const changeTask = (value: string) => {
    setTask(value as Task)
    setChosenModelId(null)
    setInput({})
    run.reset()
  }

  return (
    <>
      <PageHeader
        title="Eksplorator"
        featureId="explorer"
        description="Wpisz zdanie lub parę NLI, wybierz model i metodę wyjaśnienia. Metody i modele z kolejnych etapów są widoczne, ale zablokowane."
      />
      <Tabs value={task} onValueChange={changeTask} className="mb-4">
        <TabsList>
          {(Object.keys(TASK_LABELS) as Task[]).map((key) => (
            <TabsTrigger key={key} value={key}>
              {TASK_LABELS[key]}
            </TabsTrigger>
          ))}
        </TabsList>
      </Tabs>

      <Card className="mb-6">
        <CardContent className="space-y-5">
          <div className="grid gap-4 md:grid-cols-3">
            <OptionSelect
              label="Model"
              value={model?.id ?? ""}
              options={modelOptions(taskModels)}
              onChange={(value) => {
                setChosenModelId(value)
                run.reset()
              }}
            />
            <OptionSelect
              label="Metoda wyjaśnienia"
              value={method?.id ?? ""}
              options={methodOptions(modelMethods)}
              onChange={setChosenMethodId}
              placeholder="Brak w obecnym etapie (tylko predykcja)"
            />
            <div className="flex flex-col gap-3">
              <Label>Top-k cech: {topK}</Label>
              <Slider
                min={5}
                max={30}
                step={1}
                value={[topK]}
                onValueChange={([value]) => setTopK(value)}
                disabled={!method}
              />
            </div>
          </div>
          <TextInputs
            task={task}
            value={input}
            onChange={setInput}
            premiseHint={model?.hypothesis_only ? "Ten model widzi tylko hipotezę." : undefined}
          />
          <Button
            disabled={!model || run.isPending}
            onClick={() =>
              model && run.mutate({ modelId: model.id, method: method?.id ?? null, input })
            }
          >
            {run.isPending && <Loader2Icon className="animate-spin" />}
            Wyjaśnij
          </Button>
        </CardContent>
      </Card>

      {run.isError && (
        <Alert variant="destructive" className="mb-4">
          <AlertTitle>Nie udało się</AlertTitle>
          <AlertDescription>{run.error.message}</AlertDescription>
        </Alert>
      )}
      {run.data && run.variables && (
        <ResultPanel
          result={run.data}
          input={run.variables.input}
          hypothesisOnly={Boolean(model?.hypothesis_only)}
          lockedExplanationFeature={lockedExplanationFeature}
        />
      )}
    </>
  )
}
