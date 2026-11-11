import { CheckCircle2Icon, CircleDotIcon, CircleIcon, LockIcon, UnlockIcon } from "lucide-react"

import { PageHeader } from "@/components/Layout"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent } from "@/components/ui/card"
import type { Feature, Stage } from "@/lib/api"
import { useCapabilities } from "@/lib/queries"
import { cn } from "@/lib/utils"

const STATUS_LABEL: Record<Stage["status"], string> = {
  done: "zakończony",
  current: "w toku",
  planned: "zaplanowany",
}

function StageIcon({ status }: { status: Stage["status"] }) {
  if (status === "done") return <CheckCircle2Icon className="size-6 text-primary" />
  if (status === "current") return <CircleDotIcon className="size-6 text-primary" />
  return <CircleIcon className="size-6 text-muted-foreground" />
}

function FeatureRow({ feature }: { feature: Feature }) {
  const live = feature.status === "live"
  return (
    <li className="flex items-start gap-2 text-sm">
      {live ? (
        <UnlockIcon className="mt-0.5 size-4 shrink-0 text-primary" />
      ) : (
        <LockIcon className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
      )}
      <span className={cn(!live && "text-muted-foreground")}>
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
        title="Postęp projektu"
        featureId="progress"
        description="Sentyment i NLI dla języka angielskiego i polskiego. Etapy oraz dostępne funkcje projektu."
      />
      <Card className="mb-6">
        <CardContent>
          <div className="mb-2 flex items-baseline justify-between">
            <span className="text-sm font-medium">Odblokowane funkcje</span>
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
        {stages.map((stage) => {
          const stageFeatures = features.filter((feature) => feature.stage === stage.id)
          return (
            <li key={stage.id} className="relative">
              <span className="absolute top-0 -left-[2.85rem] rounded-full bg-background p-0.5">
                <StageIcon status={stage.status} />
              </span>
              <div className="mb-2 flex flex-wrap items-center gap-2">
                <h2 className="font-heading text-lg font-semibold">
                  Etap {stage.id}: {stage.title}
                </h2>
                <Badge variant={stage.status === "current" ? "default" : "outline"}>
                  {STATUS_LABEL[stage.status]}
                </Badge>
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
                  Harmonogram i pomysł projektu (bez funkcji w aplikacji).
                </p>
              )}
            </li>
          )
        })}
      </ol>
    </>
  )
}
