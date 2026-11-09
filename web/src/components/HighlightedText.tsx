import type { Attribution, Segment } from "@/lib/api"
import { attributionColor, attributionScale, formatAttribution } from "@/lib/explanation-style"
import { highlightParts } from "@/lib/highlights"

interface HighlightedTextProps {
  text: string
  attributions: Attribution[]
  segment: Segment
  method?: string
}

/** Token spans or explicitly labelled lexical feature highlights. */
export function HighlightedText({ text, attributions, segment, method }: HighlightedTextProps) {
  const parts = highlightParts(text, attributions, segment)
  const maxAbs = attributionScale(attributions)
  return (
    <p className="whitespace-pre-wrap leading-8">
      {parts.map((part, index) => part.score === undefined ? (
        <span key={index}>{part.text}</span>
      ) : (
        <span key={index} title={formatAttribution(part.score)} className="rounded py-0.5"
          style={{ backgroundColor: attributionColor(part.score, maxAbs, method) }}>
          {part.text}
        </span>
      ))}
    </p>
  )
}
