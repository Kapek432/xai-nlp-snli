import { useCallback, useRef, useState, type ReactNode } from "react"
import {
  BarChart3Icon,
  FlaskConicalIcon,
  GaugeIcon,
  HighlighterIcon,
  LayersIcon,
  MapIcon,
  PanelLeftCloseIcon,
  PanelLeftOpenIcon,
  ScaleIcon,
  SearchIcon,
  type LucideIcon,
} from "lucide-react"
import { NavLink, Outlet, useLocation, useNavigate } from "react-router-dom"

import { ThemeToggle } from "@/components/ThemeToggle"
import { AppTour, TOUR_STEPS } from "@/components/AppTour"
import { Button } from "@/components/ui/button"
import { StageBadge } from "@/components/StageBadge"
import { useCapabilities, useFeature } from "@/lib/queries"
import { TourDemoContext, type TourDemo } from "@/lib/tour-demo"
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
  { to: "/postep", label: "Zakres", featureId: "progress", icon: MapIcon },
]

function NavEntry({ item, compact }: { item: NavItem; compact: boolean }) {
  const feature = useFeature(item.featureId)
  const Icon = item.icon
  return (
    <NavLink
      to={item.to}
      end
      title={compact ? item.label : undefined}
      className={({ isActive }) =>
        cn(
          "flex h-9 min-w-0 items-center gap-2.5 rounded-lg px-3 text-sm motion-safe:transition-[background-color,color,padding] motion-safe:duration-200 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sidebar-ring",
          compact && "justify-center px-0 lg:justify-start lg:pl-4",
          isActive ? "bg-sidebar-primary font-semibold text-sidebar-primary-foreground" : "text-sidebar-foreground hover:bg-sidebar-accent hover:text-sidebar-accent-foreground",
        )
      }
    >
      <Icon aria-hidden className="size-4 shrink-0" />
      <span className={cn(
        "min-w-0 truncate motion-safe:transition-[max-width,opacity] motion-safe:duration-200",
        compact ? "max-w-0 opacity-0 max-lg:sr-only" : "max-w-48 opacity-100",
      )}>{item.label}</span>
      {!compact && feature && feature.status === "locked" && (
        <StageBadge stage={feature.stage} status={feature.status}
          className="shrink-0 border-current/40 bg-white/5 text-inherit" />
      )}
    </NavLink>
  )
}

function CurrentStage() {
  const { data, isError } = useCapabilities()
  if (isError) {
    return <p className="text-xs text-red-200">API niedostępne</p>
  }
  if (!data?.stages.length) return null
  const current = data.stages.find((stage) => stage.status === "current")
  if (current) {
    return (
      <p className="text-xs text-sidebar-foreground">
        W toku: {current.title}
      </p>
    )
  }
  return (
    <p className="text-xs text-sidebar-foreground">
      Projekt ukończony
    </p>
  )
}

export function Layout() {
  const [compact, setCompact] = useState(false)
  const [tourActive, setTourActive] = useState(false)
  const contentRef = useRef<HTMLElement>(null)
  const tourButton = useRef<HTMLButtonElement>(null)
  const navigate = useNavigate()
  const { pathname, key: locationKey } = useLocation()
  const [demo, setDemo] = useState<{ locationKey: string; action: TourDemo } | null>(null)
  const demonstrate = useCallback((target: string) => {
    setDemo({ locationKey, action: { target, started: false } })
  }, [locationKey])
  const tourIndex = TOUR_STEPS.findIndex(step => step.path === pathname.replace(/\/$/, "") || step.path === pathname)
  const showTour = tourActive && tourIndex >= 0

  function goToStep(index: number) {
    const path = TOUR_STEPS[index].path
    if (pathname !== path) void navigate(path)
  }

  function closeTour() {
    setTourActive(false)
    setDemo(null)
    tourButton.current?.focus()
  }

  const ToggleIcon = compact ? PanelLeftOpenIcon : PanelLeftCloseIcon
  const toggleLabel = compact ? "Rozwiń menu boczne" : "Zwiń menu boczne"

  return (
    <div className={cn("flex min-h-svh flex-col lg:h-svh lg:overflow-hidden", showTour && "h-svh overflow-hidden")}>
      <header className="flex shrink-0 items-center gap-4 border-t-4 border-t-destructive border-b bg-card px-4 py-1 sm:px-6">
        <img
          src={`${import.meta.env.BASE_URL}agh-logo.jpg`}
          alt="Akademia Górniczo-Hutnicza w Krakowie"
          width={471}
          height={744}
          className={cn("h-[76px] w-auto shrink-0 rounded-sm bg-white dark:px-2", showTour && "max-sm:h-12")}
        />
        <p className="border-l pl-4 font-heading font-semibold">XAI w analizie tekstu</p>
        <div className="ml-auto flex shrink-0 flex-wrap items-center justify-end gap-2">
          <ThemeToggle />
          <Button ref={tourButton} variant="outline" size="sm"
            onClick={() => {
              if (showTour) {
                closeTour()
                return
              }
              goToStep(0)
              setTourActive(true)
            }}>
            {showTour ? "Zakończ oprowadzenie" : "Oprowadź mnie"}
          </Button>
        </div>
      </header>
      <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
        <aside className={cn(
          "sticky top-0 z-10 flex max-h-svh shrink-0 flex-col gap-2 overflow-x-hidden overflow-y-auto border-b border-sidebar-border bg-sidebar text-sidebar-foreground lg:static lg:border-r lg:border-b-0 lg:motion-safe:transition-[width,padding] lg:motion-safe:duration-200 lg:motion-safe:ease-in-out",
          compact ? "p-2 lg:w-16" : "p-4 lg:w-60",
          showTour && "max-lg:max-h-[23svh]",
        )}>
          <nav
            id="app-navigation"
            aria-label="Zakładki aplikacji"
            className={cn("grid gap-1 lg:grid-cols-1", compact ? "grid-cols-4 sm:grid-cols-8" : "grid-cols-2 sm:grid-cols-4")}
          >
            {NAV_ITEMS.map(item => <NavEntry key={item.to} item={item} compact={compact} />)}
          </nav>
          <div className="mt-auto flex flex-col gap-2">
            <div className={compact ? "sr-only" : undefined}>
              <CurrentStage />
            </div>
            <button
              type="button"
              aria-label={toggleLabel}
              aria-expanded={!compact}
              aria-controls="app-navigation"
              title={toggleLabel}
              onClick={() => setCompact(value => !value)}
              className={cn(
                "grid size-9 shrink-0 place-items-center rounded-lg hover:bg-sidebar-accent focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sidebar-ring",
                compact ? "self-center" : "self-end",
              )}
            >
              <ToggleIcon aria-hidden className="size-4" />
            </button>
          </div>
        </aside>
        <div className="flex min-h-0 min-w-0 flex-1 flex-col">
          {showTour && <AppTour index={tourIndex} contentRef={contentRef} onStep={goToStep} onClose={closeTour} onDemonstrate={demonstrate} />}
          <main ref={contentRef} className={cn("min-w-0 flex-1 scroll-py-4 p-4 sm:p-6 lg:overflow-y-auto lg:p-8",
            showTour && "overflow-y-auto",
          )}>
            <div className="mx-auto max-w-6xl">
              <TourDemoContext.Provider value={showTour && demo?.locationKey === locationKey ? demo.action : null}>
                <Outlet />
              </TourDemoContext.Provider>
            </div>
          </main>
        </div>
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
