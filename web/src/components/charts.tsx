import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"

import type { Attribution, Prediction } from "@/lib/api"
import { cn } from "@/lib/utils"
import { attributionColor } from "@/lib/explanation-style"
import { labelText } from "@/lib/datasets"

const PRIMARY = "var(--color-chart-2)"
const MUTED = "var(--color-muted-foreground)"

const SEGMENT_PREFIX: Record<string, string> = { premise: "P: ", hypothesis: "H: " }

export function ProbabilityBars({ prediction }: { prediction: Prediction }) {
  return (
    <div className="space-y-2">
      {prediction.labels.map((label, index) => {
        const probability = prediction.probabilities[index]
        const isPredicted = index === prediction.predicted_index
        return (
          <div
            key={label}
            className="grid grid-cols-[minmax(0,6.5rem)_minmax(2.5rem,1fr)_3.25rem] items-center gap-2"
          >
            <span className={cn("truncate", isPredicted ? "font-semibold" : "text-muted-foreground")}>
              {labelText(label)}
            </span>
            <div className="h-2.5 overflow-hidden rounded-full bg-muted">
              <div
                className="h-full rounded-full"
                style={{
                  width: `${probability * 100}%`,
                  backgroundColor: isPredicted ? PRIMARY : MUTED,
                }}
              />
            </div>
            <span className="text-right text-sm tabular-nums">
              {(probability * 100).toFixed(1)}%
            </span>
          </div>
        )
      })}
    </div>
  )
}

export function AttributionChart({ attributions, method }: { attributions: Attribution[]; method?: string }) {
  const data = attributions.map((item) => ({
    name: (item.segment ? (SEGMENT_PREFIX[item.segment] ?? "") : "") + item.word,
    value: item.importance,
  }))
  const height = Math.max(160, data.length * 26)
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} layout="vertical" margin={{ left: 8, right: 16 }}>
        <CartesianGrid horizontal={false} strokeDasharray="3 3" />
        <XAxis type="number" tickFormatter={(value: number) => value.toFixed(2)} />
        <YAxis type="category" dataKey="name" width={130} interval={0} tick={{ fontSize: 12 }} />
        <Tooltip formatter={(value) => Number(value).toFixed(3)} />
        <Bar isAnimationActive={false} dataKey="value" radius={3}>
          {data.map((entry, index) => (
            <Cell key={`${entry.name}-${index}`} fill={attributionColor(entry.value, 1, method)} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}
