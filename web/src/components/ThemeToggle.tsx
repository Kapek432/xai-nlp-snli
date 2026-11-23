import { useState } from "react"
import { MoonIcon, SunIcon } from "lucide-react"

export function ThemeToggle() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"))
  const label = dark ? "Włącz jasny motyw" : "Włącz ciemny motyw"

  function toggle() {
    const next = !dark
    document.documentElement.classList.toggle("dark", next)
    setDark(next)
    try {
      localStorage.setItem("xai-theme", next ? "dark" : "light")
    } catch {
      // The theme remains usable when browser storage is unavailable.
    }
  }

  return (
    <button type="button" onClick={toggle} aria-label={label} title={label}
      className="ml-auto inline-flex shrink-0 items-center gap-2 rounded-lg border bg-secondary px-3 py-2 text-sm font-medium text-secondary-foreground hover:bg-accent focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring">
      {dark ? <SunIcon aria-hidden className="size-4" /> : <MoonIcon aria-hidden className="size-4" />}
      <span className="hidden sm:inline">{dark ? "Jasny motyw" : "Ciemny motyw"}</span>
    </button>
  )
}
