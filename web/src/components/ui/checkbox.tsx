import type { ComponentProps } from "react"
import { CheckIcon } from "lucide-react"

export function Checkbox(props: Omit<ComponentProps<"input">, "type" | "className">) {
  return (
    <span className="relative inline-flex size-4 shrink-0">
      <input {...props} type="checkbox" className="peer sr-only" />
      <span
        aria-hidden="true"
        className="grid size-full place-items-center rounded-[5px] border border-input bg-background text-primary-foreground transition-colors peer-checked:border-primary peer-checked:bg-primary peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-ring peer-disabled:opacity-50 [&>svg]:opacity-0 peer-checked:[&>svg]:opacity-100"
      >
        <CheckIcon className="size-3" strokeWidth={3} />
      </span>
    </span>
  )
}
