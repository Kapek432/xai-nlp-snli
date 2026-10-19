import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import type { ModelInput, Task, SnliExample } from "@/lib/api"
import { useExamples, useDatasets } from "@/lib/queries"

interface TextInputsProps {
  task: Task
  value: ModelInput
  onChange: (value: ModelInput) => void
  premiseHint?: string
}

function truncate(text: string, length = 48): string {
  return text.length > length ? `${text.slice(0, length)}...` : text
}

export function TextInputs({ task, value, onChange, premiseHint }: TextInputsProps) {
  const { data: examples } = useExamples()
  const { data: datasets = [] } = useDatasets()
  const dataset = datasets.find(item => item.id === task)
  const isSentiment = dataset?.task_type === "sentiment"
  const datasetExamples = examples?.[task] ?? []

  if (!dataset) return <p className="text-sm text-muted-foreground">Ładowanie opisu danych…</p>

  const chips =
    isSentiment
      ? (datasetExamples as string[]).map((text) => ({ label: truncate(text), input: { text } }))
      : (datasetExamples as SnliExample[]).map((pair) => ({ label: truncate(pair.hypothesis), input: pair }))


  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs text-muted-foreground">Przykłady:</span>
        {chips.map((chip) => (
          <Button key={chip.label} variant="outline" size="sm" onClick={() => onChange(chip.input)}>
            {chip.label}
          </Button>
        ))}
      </div>
      {isSentiment ? (
        <div className="flex flex-col gap-1.5">
          <Label htmlFor="text">Tekst</Label>
          <Textarea
            id="text"
            rows={3}
            value={value.text ?? ""}
            placeholder={dataset.language === "pl" ? "Wpisz opinię po polsku…" : "Wpisz tekst po angielsku…"}
            onChange={(event) => onChange({ text: event.target.value })}
          />
        </div>
      ) : (
        <div className="grid gap-3 md:grid-cols-2">
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="premise">Przesłanka (P)</Label>
            <Textarea
              id="premise"
              rows={3}
              value={value.premise ?? ""}
              onChange={(event) => onChange({ ...value, premise: event.target.value })}
            />
            {premiseHint && <p className="text-xs text-muted-foreground">{premiseHint}</p>}
          </div>
          <div className="flex flex-col gap-1.5">
            <Label htmlFor="hypothesis">Hipoteza (H)</Label>
            <Textarea
              id="hypothesis"
              rows={3}
              value={value.hypothesis ?? ""}
              onChange={(event) => onChange({ ...value, hypothesis: event.target.value })}
            />
          </div>
        </div>
      )}
    </div>
  )
}
