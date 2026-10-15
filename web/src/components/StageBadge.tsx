import { CheckIcon, LockIcon } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import type { FeatureStatus } from "@/lib/api"
import { cn } from "@/lib/utils"

interface StageBadgeProps {
  stage: number
  status: FeatureStatus
  className?: string
}

export function StageBadge({ stage, status, className }: StageBadgeProps) {
  if (status === "live") {
    return (
      <Badge variant="secondary" className={cn("gap-1", className)}>
        <CheckIcon className="size-3" />
        Etap {stage}
      </Badge>
    )
  }
  return (
    <Badge variant="outline" className={cn("gap-1 text-muted-foreground", className)}>
      <LockIcon className="size-3" />
      Etap {stage}
    </Badge>
  )
}
