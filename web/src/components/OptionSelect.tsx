import type { ReactNode } from "react"

import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"

export interface Option {
  value: string
  label: string
  disabled?: boolean
  suffix?: ReactNode
}

interface OptionSelectProps {
  label: string
  value: string
  options: Option[]
  onChange: (value: string) => void
  placeholder?: string
}

export function OptionSelect({ label, value, options, onChange, placeholder }: OptionSelectProps) {
  return (
    <div className="flex flex-col gap-1.5">
      <Label>{label}</Label>
      <Select value={value} onValueChange={onChange}>
        <SelectTrigger aria-label={label} className="w-full">
          <SelectValue placeholder={placeholder} />
        </SelectTrigger>
        <SelectContent position="popper">
          {options.map((option) => (
            <SelectItem key={option.value} value={option.value} disabled={option.disabled}>
              <span className="flex w-full items-center justify-between gap-3">
                <span>{option.label}</span>
                {option.suffix}
              </span>
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}
