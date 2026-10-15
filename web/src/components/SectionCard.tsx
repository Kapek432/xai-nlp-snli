import type { ReactNode } from "react"

import { LockedOverlay, SampleDataNote } from "@/components/LockedOverlay"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { useFeature } from "@/lib/queries"

interface SectionCardProps {
  title: string
  description?: string
  featureId: string
  children: ReactNode
  className?: string
}

/** A card gated by a feature flag; locked cards show sample data under an overlay. */
export function SectionCard({ title, description, featureId, children, className }: SectionCardProps) {
  const feature = useFeature(featureId)
  return (
    <LockedOverlay featureId={featureId} className={className} title={title}>
      <Card className="h-full">
        <CardHeader>
          <CardTitle>{title}</CardTitle>
          {description && <CardDescription>{description}</CardDescription>}
        </CardHeader>
        <CardContent>
          {feature?.status === "locked" && <SampleDataNote />}
          {children}
        </CardContent>
      </Card>
    </LockedOverlay>
  )
}
