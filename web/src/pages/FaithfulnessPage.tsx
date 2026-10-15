import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"

import { PageHeader } from "@/components/Layout"
import { SectionCard } from "@/components/SectionCard"
import { FAITHFULNESS_CURVES, METHOD_TIMES } from "@/mocks/stages"

const SERIES = ["IG", "LIME", "SHAP", "Rollout", "Losowe"]
const COLORS = [
  "var(--color-chart-1)",
  "var(--color-chart-2)",
  "var(--color-chart-3)",
  "var(--color-chart-4)",
  "var(--color-muted-foreground)",
]

export function FaithfulnessPage() {
  return (
    <>
      <PageHeader
        title="Wierność wyjaśnień"
        featureId="faithfulness"
        description="Comprehensiveness i sufficiency vs odsetek usuniętych słów k, z 95% przedziałami bootstrap, dla dwóch strategii usuwania (delete / mask)."
      />
      <div className="grid gap-4 lg:grid-cols-2">
        <SectionCard
          featureId="faithfulness"
          title="Comprehensiveness vs k"
          description="DistilBERT, SST-2, strategia delete"
          className="lg:col-span-2"
        >
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={FAITHFULNESS_CURVES}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="k" />
              <YAxis domain={[0, 0.8]} />
              <Tooltip />
              <Legend />
              {SERIES.map((name, index) => (
                <Line
                  isAnimationActive={false}
                  key={name}
                  dataKey={name}
                  stroke={COLORS[index]}
                  strokeWidth={2}
                  strokeDasharray={name === "Losowe" ? "5 5" : undefined}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </SectionCard>
        <SectionCard
          featureId="faithfulness"
          title="Koszt metod"
          description="Średni czas na przykład (ms)"
          className="lg:col-span-2"
        >
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={METHOD_TIMES} layout="vertical" margin={{ left: 24 }}>
              <CartesianGrid horizontal={false} strokeDasharray="3 3" />
              <XAxis type="number" scale="log" domain={[1, 2000]} />
              <YAxis type="category" dataKey="method" width={190} />
              <Tooltip />
              <Bar isAnimationActive={false} dataKey="ms" fill="var(--color-chart-2)" radius={3} />
            </BarChart>
          </ResponsiveContainer>
        </SectionCard>
      </div>
    </>
  )
}
