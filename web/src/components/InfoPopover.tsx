import type { ReactNode } from "react"
import { InfoIcon } from "lucide-react"
import { Popover } from "radix-ui"

import { Button } from "@/components/ui/button"

export function InfoPopover({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Popover.Root>
      <Popover.Trigger asChild>
        <Button type="button" variant="ghost" size="icon-sm" className="text-muted-foreground" aria-label={label}>
          <InfoIcon aria-hidden="true" />
        </Button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          aria-label={label}
          align="start"
          sideOffset={6}
          collisionPadding={12}
          className="z-50 w-80 max-w-[calc(100vw-1.5rem)] space-y-2 rounded-lg border border-input bg-popover px-3.5 py-3 text-sm text-popover-foreground shadow-lg"
        >
          {children}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}
