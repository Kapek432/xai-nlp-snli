import { createContext, useContext, useEffect, useEffectEvent } from "react"

export interface TourDemo {
  target: string
  started: boolean
}

export const TourDemoContext = createContext<TourDemo | null>(null)

export function useTourDemo(target: string, ready: boolean, action: () => void) {
  const demo = useContext(TourDemoContext)
  const perform = useEffectEvent(action)

  useEffect(() => {
    if (!ready || demo?.target !== target || demo.started) return
    demo.started = true
    perform()
  }, [demo, ready, target])
}
