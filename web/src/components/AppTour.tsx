import { useEffect, useRef, type RefObject } from "react"

import { Button } from "@/components/ui/button"

export const TOUR_STEPS = [
  {
    path: "/", target: "explorer-example", title: "Wyjaśnij predykcję",
    description: "Wybierz przykładowy tekst i kliknij „Wyjaśnij”. W wyniku zobaczysz przewidzianą klasę i słowa, którym metoda przypisała największą wagę.",
  },
  {
    path: "/wyniki", target: "results-filters", title: "Porównaj jakość modeli",
    description: "Zmień zbiór i sprawdź tabelę pod filtrami. Accuracy to odsetek trafnych predykcji. Macro-F1 liczy F1 osobno dla każdej klasy i uśrednia wyniki.",
  },
  {
    path: "/porownanie", target: "comparison-methods", title: "Zestaw różne wyjaśnienia",
    description: "Zaznacz dwie metody dla tego samego tekstu i modelu. Możesz porównać podświetlenia słów oraz obliczyć comp/suff, by sprawdzić reakcję modelu na usunięcie lub pozostawienie wskazanych słów. LIME i SHAP mogą liczyć dłużej.",
  },
  {
    path: "/wiernosc", target: "faithfulness-filters", title: "Sprawdź wierność wyjaśnienia",
    description: "Przełącz strategię z usuwania na maskowanie i porównaj zapisane wyniki. Wyższe comp oznacza większy spadek prawdopodobieństwa klasy po usunięciu ważnych słów. Niższe suff oznacza mniejszy spadek po pozostawieniu tylko ważnych słów.",
  },
  {
    path: "/artefakty", target: "nli-models", title: "Sprawdź, czy model potrzebuje przesłanki",
    description: "Porównaj model widzący oba zdania z modelem widzącym samą hipotezę. Podmień przesłankę i sprawdź, czy model pary zmienia predykcję.",
  },
  {
    path: "/esnli", target: "esnli-pair", title: "Porównaj wyjaśnienie z adnotacją człowieka",
    description: "Wybierz parę i porównaj zaznaczenia pod listą. IoU to odsetek wspólnie wskazanych pozycji wśród wszystkich pozycji wskazanych przez człowieka lub metodę.",
  },
  {
    path: "/ablacje", target: "ablation-filters", title: "Sprawdź wpływ ustawień Integrated Gradients",
    description: "Zmień próg wyboru słów i porównaj wyniki wariantów w tabeli. Ablacja zmienia jedno ustawienie względem konfiguracji odniesienia.",
  },
  {
    path: "/postep", target: "project-stages", title: "Zobacz etapy projektu",
    description: "Przejrzyj listę etapów i przypisane do nich funkcje. Ikony pokazują, które funkcje są dostępne.",
  },
] as const

interface AppTourProps {
  index: number
  contentRef: RefObject<HTMLElement | null>
  onStep: (index: number) => void
  onClose: () => void
}

export function AppTour({ index, contentRef, onStep, onClose }: AppTourProps) {
  const step = TOUR_STEPS[index]
  const headingRef = useRef<HTMLHeadingElement>(null)

  useEffect(() => {
    headingRef.current?.focus({ preventScroll: true })
    const content = contentRef.current
    if (!content) return

    content.scrollTop = 0
    let highlighted: HTMLElement | null = null
    const syncHighlight = () => {
      const target = content.querySelector<HTMLElement>(`[data-tour-target="${step.target}"]`)
      if (target === highlighted) return
      highlighted?.removeAttribute("data-tour-highlight")
      highlighted = target
      if (!target) return
      target.setAttribute("data-tour-highlight", "")
      target.scrollIntoView({ block: "nearest", inline: "nearest" })
    }

    syncHighlight()
    // Some targets appear only after data loads or after a model is selected.
    const observer = new MutationObserver(syncHighlight)
    observer.observe(content, { childList: true, subtree: true })
    return () => {
      observer.disconnect()
      highlighted?.removeAttribute("data-tour-highlight")
    }
  }, [contentRef, step])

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
