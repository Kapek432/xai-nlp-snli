import { HighlightedText } from "@/components/HighlightedText"
import { PageHeader } from "@/components/Layout"
import { SectionCard } from "@/components/SectionCard"
import { SimpleTable } from "@/components/SimpleTable"
import { fixed } from "@/lib/format"
import type { Attribution } from "@/lib/api"
import { ESNLI_AGREEMENT } from "@/mocks/stages"

const PREMISE = "A man is sleeping on a park bench."
const HYPOTHESIS = "Someone is running around a lake."

const HUMAN: Attribution[] = [
  { word: "sleeping", importance: 1, segment: "premise" },
  { word: "running", importance: 1, segment: "hypothesis" },
]
const METHOD: Attribution[] = [
  { word: "sleeping", importance: 0.7, segment: "premise" },
  { word: "bench", importance: 0.2, segment: "premise" },
  { word: "running", importance: 0.8, segment: "hypothesis" },
  { word: "lake", importance: 0.3, segment: "hypothesis" },
]

function Pair({ attributions }: { attributions: Attribution[] }) {
  return (
    <div>
      <HighlightedText text={PREMISE} attributions={attributions} segment="premise" />
      <HighlightedText text={HYPOTHESIS} attributions={attributions} segment="hypothesis" />
    </div>
  )
}

export function EsnliPage() {
  return (
    <>
      <PageHeader
        title="Zgodność z e-SNLI"
        featureId="esnli_agreement"
        description="Wiarygodność: czy top-k słów metody pokrywa się z ludzkimi zaznaczeniami z e-SNLI."
      />
      <div className="grid gap-4 lg:grid-cols-2">
        <SectionCard featureId="esnli_agreement" title="Przykład: człowiek vs metoda">
          <p className="text-xs font-medium text-muted-foreground">Zaznaczenia ludzi</p>
          <Pair attributions={HUMAN} />
          <p className="mt-3 text-xs font-medium text-muted-foreground">SHAP (top-4)</p>
          <Pair attributions={METHOD} />
        </SectionCard>
        <SectionCard
          featureId="esnli_agreement"
          title="Metryki zgodności"
          description="DistilBERT, SNLI test, k = 20%"
        >
          <SimpleTable
            rows={ESNLI_AGREEMENT}
            columns={[
              { header: "Metoda", cell: (row) => row.method },
              { header: "Precision", cell: (row) => fixed(row.precision), numeric: true },
              { header: "Recall", cell: (row) => fixed(row.recall), numeric: true },
              { header: "F1", cell: (row) => fixed(row.f1), numeric: true },
              { header: "IoU", cell: (row) => fixed(row.iou), numeric: true },
            ]}
          />
        </SectionCard>
      </div>
    </>
  )
}
