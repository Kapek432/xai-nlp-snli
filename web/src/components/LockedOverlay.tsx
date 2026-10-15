import type { ReactNode } from "react"
import { LockIcon } from "lucide-react"

import { useFeature } from "@/lib/queries"
import { cn } from "@/lib/utils"

interface LockedOverlayProps {
  featureId: string
  children: ReactNode
  className?: string
  /** Section title shown instead of the feature's title and description. */
  title?: string
}

/**
 * Renders a feature's view; while the feature is locked the view (filled with
 * sample data) is blurred and covered with "available in stage X".
 */
export function LockedOverlay({ featureId, children, className, title }: LockedOverlayProps) {
  const feature = useFeature(featureId)
  if (feature?.status === "live") {
    return <div className={className}>{children}</div>
  }
  const blurred = (
    <div aria-hidden className="pointer-events-none select-none blur-[3px] opacity-60">
      {children}
    </div>
  )
  // Until capabilities load, sample data must not look like real results.
  if (!feature) {
    return <div className={cn("overflow-hidden rounded-xl", className)}>{blurred}</div>
  }
  return (
    <div className={cn("relative overflow-hidden rounded-xl", className)}>
      {blurred}
      <div className="absolute inset-0 flex items-center justify-center bg-background/40 p-4">
        <div className="max-w-sm rounded-xl border bg-card p-5 text-center shadow-lg">
          <div className="mx-auto mb-3 flex size-10 items-center justify-center rounded-full bg-muted">
            <LockIcon className="size-5 text-muted-foreground" />
          </div>
          <p className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
            Dostępne w Etapie {feature.stage}
          </p>
          <p className="mt-1 font-heading text-base font-semibold">{title ?? feature.title}</p>
          {!title && <p className="mt-1 text-sm text-muted-foreground">{feature.description}</p>}
        </div>
      </div>
    </div>
  )
}

export function SampleDataNote() {
  return (
    <p className="mb-2 text-xs text-muted-foreground italic">
      Dane przykładowe (atrapa widoku, nie wyniki eksperymentu).
    </p>
  )
}
