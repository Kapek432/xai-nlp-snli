import { CheckCircle2Icon, UnlockIcon } from "lucide-react"

import { PageHeader } from "@/components/Layout"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent } from "@/components/ui/card"
import type { Feature, Stage } from "@/lib/api"
import { useCapabilities } from "@/lib/queries"

function FeatureRow({ feature }: { feature: Feature }) {
  return (
    <li className="flex items-start gap-2 text-sm">
      <UnlockIcon className="mt-0.5 size-4 shrink-0 text-primary" />
      <span>
        <span className="font-medium">{feature.title}</span> - {feature.description}
      </span>
    </li>
  )
}

export function ProgressPage() {
  const { data } = useCapabilities()
  const stages = data?.stages ?? []
  const features = data?.features ?? []
  const liveCount = features.filter((feature) => feature.status === "live").length

  return (
    <>
      <PageHeader
        title="Zakres projektu"
        featureId="progress"
        description="Ukończony zakres Studio Projektowego: sentyment i NLI (EN/PL), modele, metody XAI oraz widoki aplikacji."
      />
      <Card className="mb-6">
        <CardContent>
          <div className="mb-2 flex items-baseline justify-between">
            <span className="text-sm font-medium">Dostępne funkcje w aplikacji</span>
            <span className="text-sm tabular-nums text-muted-foreground">
              {liveCount} / {features.length}
            </span>
          </div>
          <div className="h-2.5 overflow-hidden rounded-full bg-muted">
            <div
              className="h-full rounded-full bg-primary"
              style={{ width: `${features.length ? (liveCount / features.length) * 100 : 0}%` }}
            />
          </div>
        </CardContent>
      </Card>
      <ol data-tour-target="project-stages" className="relative space-y-6 border-l pl-8">
        {stages.map((stage: Stage) => {
          const stageFeatures = features.filter((feature) => feature.stage === stage.id)
          return (
            <li key={stage.id} className="relative">
              <span className="absolute top-0 -left-[2.85rem] rounded-full bg-background p-0.5">
                <CheckCircle2Icon className="size-6 text-primary" />
              </span>
              <div className="mb-2 flex flex-wrap items-center gap-2">
                <h2 className="font-heading text-lg font-semibold">
                  {stage.title}
                </h2>
                <Badge variant="outline">ukończony</Badge>
                <span className="text-sm text-muted-foreground">{stage.meeting}</span>
              </div>
              {stageFeatures.length ? (
                <ul className="space-y-1.5">
                  {stageFeatures.map((feature) => (
                    <FeatureRow key={feature.id} feature={feature} />
                  ))}
                </ul>
              ) : (
                <p className="text-sm text-muted-foreground">
                  Kamienie milowe i harmonogram (bez osobnych widoków w aplikacji).
                </p>
              )}
            </li>
          )
        })}
      </ol>
    </>
  )
}
