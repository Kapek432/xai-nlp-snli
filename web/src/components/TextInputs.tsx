import { Button } from "@/components/ui/button"
import { Label } from "@/components/ui/label"
import { Textarea } from "@/components/ui/textarea"
import type { ModelInput, Task } from "@/lib/api"
import { useExamples } from "@/lib/queries"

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

  const chips =
    task === "sst2"
      ? (examples?.sst2 ?? []).map((text) => ({ label: truncate(text), input: { text } }))
      : (examples?.snli ?? []).map((pair) => ({ label: truncate(pair.hypothesis), input: pair }))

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
      {task === "sst2" ? (
        <div className="flex flex-col gap-1.5">
          <Label htmlFor="text">Zdanie</Label>
          <Textarea
            id="text"
            rows={3}
            value={value.text ?? ""}
            placeholder="Np. Not a bad film, but it never quite takes off."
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
