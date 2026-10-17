import type { Attribution, Segment } from "@/lib/api"
import { highlightParts } from "@/lib/highlights"

interface HighlightedTextProps {
  text: string
  attributions: Attribution[]
  segment: Segment
}

function background(score: number, maxAbs: number): string {
  const alpha = (0.15 + 0.6 * (Math.abs(score) / maxAbs)).toFixed(2)
  return score >= 0 ? `rgba(22, 163, 74, ${alpha})` : `rgba(220, 38, 38, ${alpha})`
}

/** Token spans or explicitly labelled lexical feature highlights. */
export function HighlightedText({ text, attributions, segment }: HighlightedTextProps) {
  const parts = highlightParts(text, attributions, segment)
  const maxAbs = Math.max(...parts.map(part => Math.abs(part.score ?? 0)), 1e-9)
  return (
    <p className="whitespace-pre-wrap leading-8">
      {parts.map((part, index) => part.score === undefined ? (
        <span key={index}>{part.text}</span>
      ) : (
        <span key={index} title={part.score.toFixed(3)} className="rounded py-0.5"
          style={{ backgroundColor: background(part.score, maxAbs) }}>
          {part.text}
        </span>
      ))}
    </p>
  )
}
