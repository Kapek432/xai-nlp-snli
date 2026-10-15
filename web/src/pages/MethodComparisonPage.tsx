import { HighlightedText } from "@/components/HighlightedText"
import { PageHeader } from "@/components/Layout"
import { SectionCard } from "@/components/SectionCard"
import { SimpleTable } from "@/components/SimpleTable"
import { fixed } from "@/lib/format"
import { COMP_SUFF_EXAMPLE, METHOD_SAMPLES } from "@/mocks/stages"
import { SAMPLE_SENTENCE } from "@/mocks/attributions"

export function MethodComparisonPage() {
  return (
    <>
      <PageHeader
        title="Porównanie metod"
        featureId="method_comparison"
        description="Wszystkie metody XAI dla jednego przykładu obok siebie, na wybranym modelu (TF-IDF, BiLSTM, DistilBERT)."
      />
      <div className="grid gap-4">
        <SectionCard
          featureId="method_comparison"
          title="Heatmapy metod"
          description={`DistilBERT, SST-2: "${SAMPLE_SENTENCE}"`}
        >
          <div className="grid gap-x-8 gap-y-3 md:grid-cols-2">
            {METHOD_SAMPLES.map((sample) => (
              <div key={sample.method}>
                <p className="text-xs font-medium text-muted-foreground">{sample.method}</p>
                <HighlightedText
                  text={SAMPLE_SENTENCE}
                  attributions={sample.attributions}
                  segment="text"
                />
              </div>
            ))}
          </div>
        </SectionCard>
        <SectionCard
          featureId="faithfulness_preview"
          title="Comprehensiveness i sufficiency dla przykładu"
          description="Comp: im wyżej, tym lepiej. Suff: im bliżej zera, tym lepiej. Średnia po k = 1, 5, 10, 20, 50%."
        >
          <SimpleTable
            rows={COMP_SUFF_EXAMPLE}
            columns={[
              { header: "Metoda", cell: (row) => row.method },
              { header: "comp", cell: (row) => fixed(row.comp), numeric: true },
              { header: "suff", cell: (row) => fixed(row.suff), numeric: true },
            ]}
          />
        </SectionCard>
      </div>
    </>
  )
}
