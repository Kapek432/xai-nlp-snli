import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"

import { PageHeader } from "@/components/Layout"
import { SectionCard } from "@/components/SectionCard"
import { AGGREGATION_ABLATION, IG_STEPS_ABLATION } from "@/mocks/stages"

export function AblationsPage() {
  return (
    <>
      <PageHeader
        title="Ablacje"
        featureId="ablations"
        description="Wpływ wyborów konstrukcyjnych: agregacja podsłów, baseline IG, logit vs prawdopodobieństwo, liczba kroków IG."
      />
      <div className="grid gap-4 lg:grid-cols-2">
        <SectionCard
          featureId="ablations"
          title="Agregacja podsłów do słów"
          description="Comprehensiveness IG na DistilBERT"
        >
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={AGGREGATION_ABLATION}>
              <CartesianGrid vertical={false} strokeDasharray="3 3" />
              <XAxis dataKey="aggregation" />
              <YAxis domain={[0, 0.6]} />
              <Tooltip />
              <Bar isAnimationActive={false} dataKey="comp" fill="var(--color-chart-3)" radius={4} />
            </BarChart>
          </ResponsiveContainer>
        </SectionCard>
        <SectionCard
          featureId="ablations"
          title="Błąd zupełności IG vs liczba kroków m"
          description="Względny błąd delta(m)"
        >
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={IG_STEPS_ABLATION}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="steps" />
              <YAxis scale="log" domain={[0.001, 0.5]} />
              <Tooltip />
              <Line isAnimationActive={false} dataKey="delta" stroke="var(--color-chart-1)" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </SectionCard>
      </div>
    </>
  )
}
