import { useEffect, useRef, type RefObject } from "react"

import { Button } from "@/components/ui/button"

export const TOUR_STEPS = [
  {
    path: "/", target: "explorer-example", title: "Wyjaśnij predykcję",
    result: "explorer-result",
    description: "Wpisz własny tekst lub wybierz przykład. Zobaczysz przewidzianą klasę i podświetlenie słów ważnych dla wyniku.",
  },
  {
    path: "/wyniki", target: "results-filters", title: "Porównaj jakość modeli",
    result: "results-table",
    description: "Wybierz zbiór danych i porównaj wyniki modeli w tabeli według Accuracy i Macro-F1.",
  },
  {
    path: "/porownanie", target: "comparison-methods", title: "Zestaw różne wyjaśnienia",
    result: "comparison-result",
    description: "Wybierz kilka metod, aby zestawić ich zaznaczenia dla tego samego tekstu. Włącz comp/suff, aby sprawdzić, jak model reaguje na usunięcie lub pozostawienie zaznaczonych słów.",
  },
  {
    path: "/wiernosc", target: "faithfulness-filters", title: "Sprawdź wierność wyjaśnienia",
    result: "faithfulness-chart",
    description: "Przełącz między usuwaniem a maskowaniem słów i porównaj zapisane wyniki metod na wykresach.",
  },
  {
    path: "/artefakty", target: "nli-models", title: "Sprawdź, czy model potrzebuje przesłanki",
    result: "nli-result",
    description: "Podmień przesłankę i zobacz, jak zmieni się predykcja. Gdy dostępny jest model samej hipotezy, możesz porównać jego wynik z predykcją dla całej pary.",
  },
  {
    path: "/esnli", target: "esnli-pair", title: "Porównaj wyjaśnienie z adnotacją człowieka",
    result: "esnli-highlights",
    description: "Wybierz parę zdań i zobacz, które słowa zaznaczył człowiek, a które wskazały metody. Wynik IoU pokazuje stopień zgodności tych zaznaczeń.",
  },
  {
    path: "/ablacje", target: "ablation-filters", title: "Sprawdź wpływ ustawień Integrated Gradients",
    result: "ablation-table",
    description: "Zmień próg wyboru słów i porównaj w tabeli, jak różne ustawienia Integrated Gradients wpływają na wyniki comp/suff.",
  },
  {
    path: "/postep", target: "project-stages", title: "Zobacz etapy projektu",
    description: "Przejrzyj etapy projektu i sprawdź, jakie funkcje są dostępne w aplikacji.",
  },
] as const

interface AppTourProps {
  index: number
  contentRef: RefObject<HTMLElement | null>
  onStep: (index: number) => void
  onClose: () => void
  onDemonstrate: (target: string) => void
}

export function AppTour({ index, contentRef, onStep, onClose, onDemonstrate }: AppTourProps) {
  const step = TOUR_STEPS[index]
  const headingRef = useRef<HTMLHeadingElement>(null)

  useEffect(() => {
    headingRef.current?.focus({ preventScroll: true })
    const content = contentRef.current
    if (!content) return

    content.scrollTop = 0
    let highlighted: HTMLElement | null = null
    let timer: number | undefined
    let showResult = false
    const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches

    const syncHighlight = () => {
      const targetId = showResult && "result" in step ? step.result : step.target
      const target = content.querySelector<HTMLElement>(`[data-tour-target="${targetId}"]`)
      if (!target || target === highlighted) return

      highlighted?.removeAttribute("data-tour-highlight")
      highlighted = target
      target.setAttribute("data-tour-highlight", "")
      target.scrollIntoView({
        block: target.offsetHeight > content.clientHeight ? "start" : "center",
        inline: "nearest",
        behavior: reduceMotion ? "instant" : "smooth",
      })

      if (!showResult && "result" in step && timer === undefined) {
        timer = window.setTimeout(() => {
          onDemonstrate(step.target)
          timer = window.setTimeout(() => {
            showResult = true
            syncHighlight()
          }, 500)
        }, 850)
      }
    }

    syncHighlight()
    const observer = new MutationObserver(syncHighlight)
    observer.observe(content, { childList: true, subtree: true })
    return () => {
      window.clearTimeout(timer)
      observer.disconnect()
      highlighted?.removeAttribute("data-tour-highlight")
    }
  }, [contentRef, onDemonstrate, step])

  return (
    <section aria-labelledby="app-tour-heading" className="max-h-[40svh] shrink-0 overflow-y-auto border-b border-primary/30 bg-accent px-4 py-3 sm:px-6">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-x-6 gap-y-3">
        <div className="min-w-0 flex-1 basis-72">
          <p className="text-xs font-medium text-accent-foreground">Oprowadzenie · {index + 1} / {TOUR_STEPS.length}</p>
          <h2 id="app-tour-heading" ref={headingRef} tabIndex={-1} className="font-semibold outline-none">{step.title}</h2>
          <p className="text-sm text-muted-foreground">{step.description}</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button variant="outline" size="sm" onClick={onClose}>Zakończ</Button>
          <Button variant="outline" size="sm" disabled={index === 0} onClick={() => onStep(index - 1)}>Wstecz</Button>
          {index < TOUR_STEPS.length - 1 && <Button size="sm" onClick={() => onStep(index + 1)}>Dalej</Button>}
        </div>
      </div>
    </section>
  )
}
