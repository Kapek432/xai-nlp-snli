import type { ReactNode } from "react"
import {
  BarChart3Icon,
  FlaskConicalIcon,
  GaugeIcon,
  HighlighterIcon,
  LayersIcon,
  MapIcon,
  ScaleIcon,
  SearchIcon,
  type LucideIcon,
} from "lucide-react"
import { NavLink, Outlet } from "react-router-dom"

import { StageBadge } from "@/components/StageBadge"
import { useCapabilities, useFeature } from "@/lib/queries"
import { cn } from "@/lib/utils"

interface NavItem {
  to: string
  label: string
  featureId: string
  icon: LucideIcon
}

const NAV_ITEMS: NavItem[] = [
  { to: "/", label: "Eksplorator", featureId: "explorer", icon: SearchIcon },
  { to: "/wyniki", label: "Wyniki modeli", featureId: "results", icon: BarChart3Icon },
  { to: "/porownanie", label: "Porównanie metod", featureId: "method_comparison", icon: LayersIcon },
  { to: "/wiernosc", label: "Wierność", featureId: "faithfulness", icon: GaugeIcon },
  { to: "/artefakty", label: "Artefakty NLI", featureId: "artifacts", icon: ScaleIcon },
  { to: "/esnli", label: "Zgodność e-SNLI", featureId: "esnli_agreement", icon: HighlighterIcon },
  { to: "/ablacje", label: "Ablacje", featureId: "ablations", icon: FlaskConicalIcon },
  { to: "/postep", label: "Postęp", featureId: "progress", icon: MapIcon },
]

function NavEntry({ item }: { item: NavItem }) {
  const feature = useFeature(item.featureId)
  const Icon = item.icon
  return (
    <NavLink
      to={item.to}
      end
      className={({ isActive }) =>
        cn(
          "flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sidebar-ring",
          isActive ? "bg-sidebar-primary font-semibold text-sidebar-primary-foreground" : "text-sidebar-foreground hover:bg-sidebar-accent hover:text-sidebar-accent-foreground",
        )
      }
    >
      <Icon className="size-4 shrink-0" />
      <span className="flex-1">{item.label}</span>
      {feature && feature.status === "locked" && (
        <StageBadge stage={feature.stage} status={feature.status} />
      )}
    </NavLink>
  )
}

function CurrentStage() {
  const { data, isError } = useCapabilities()
  if (isError) {
    return <p className="text-xs text-red-200">API niedostępne</p>
  }
  const current = data?.stages.find((stage) => stage.status === "current")
  if (!current) return null
  return (
    <p className="text-xs text-sidebar-foreground">
      Obecnie: Etap {current.id} ({current.title})
    </p>
  )
}

export function Layout() {
  return (
    <div className="flex min-h-svh flex-col">
      <header className="flex items-center gap-4 border-t-4 border-t-destructive border-b bg-card px-4 py-1 sm:px-6">
        <img
          src={`${import.meta.env.BASE_URL}agh-logo.jpg`}
          alt="Akademia Górniczo-Hutnicza w Krakowie"
          width={471}
          height={744}
          className="h-[76px] w-auto shrink-0"
        />
        <p className="border-l pl-4 font-heading font-semibold">XAI w analizie tekstu</p>
      </header>
      <div className="flex flex-1 flex-col lg:flex-row">
        <aside className="flex flex-col gap-4 border-b border-sidebar-border bg-sidebar p-4 text-sidebar-foreground lg:sticky lg:top-0 lg:max-h-svh lg:w-60 lg:shrink-0 lg:gap-6 lg:overflow-y-auto lg:border-r lg:border-b-0">
          <nav aria-label="Zakładki aplikacji" className="grid grid-cols-2 gap-1 sm:grid-cols-4 lg:grid-cols-1">
            {NAV_ITEMS.map((item) => (
              <NavEntry key={item.to} item={item} />
            ))}
          </nav>
          <div className="mt-auto">
            <CurrentStage />
          </div>
        </aside>
        <main className="min-w-0 flex-1 p-4 sm:p-6 lg:p-8">
          <div className="mx-auto max-w-6xl">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  )
}

export function PageHeader({
  title,
  description,
  featureId,
}: {
  title: string
  description: ReactNode
  featureId?: string
}) {
  const feature = useFeature(featureId ?? "")
  return (
    <header className="mb-6">
      <div className="flex flex-wrap items-center gap-3">
        <h1 className="font-heading text-2xl font-semibold tracking-tight sm:text-3xl">{title}</h1>
        {feature && <StageBadge stage={feature.stage} status={feature.status} />}
      </div>
      <p className="mt-1 text-muted-foreground">{description}</p>
    </header>
  )
}
