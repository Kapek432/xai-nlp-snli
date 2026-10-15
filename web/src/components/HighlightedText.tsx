import type { Attribution, Segment } from "@/lib/api"

const TOKEN_PATTERN = /\w+|[^\w\s]/gu

interface HighlightedTextProps {
  text: string
  attributions: Attribution[]
  segment: Segment
}

function unigramScores(attributions: Attribution[], segment: Segment): Map<string, number> {
  const scores = new Map<string, number>()
  for (const item of attributions) {
    // Multi-word n-grams cannot be mapped onto single tokens; they stay in the chart.
    if (item.word.includes(" ")) continue
    if (item.segment !== null && item.segment !== segment) continue
    scores.set(item.word.toLowerCase(), item.importance)
  }
  return scores
}

function background(score: number, maxAbs: number): string {
  const alpha = (0.15 + 0.6 * (Math.abs(score) / maxAbs)).toFixed(2)
  return score >= 0 ? `rgba(22, 163, 74, ${alpha})` : `rgba(220, 38, 38, ${alpha})`
}

/** Text with word backgrounds: green supports the predicted class, red opposes it. */
export function HighlightedText({ text, attributions, segment }: HighlightedTextProps) {
  const scores = unigramScores(attributions, segment)
  const maxAbs = Math.max(...[...scores.values()].map(Math.abs), 1e-9)
  const tokens = text.match(TOKEN_PATTERN) ?? []
  return (
    <p className="leading-8">
      {tokens.map((token, index) => {
        const score = scores.get(token.toLowerCase())
        const space = index > 0 && /\w/u.test(token) ? " " : ""
        if (score === undefined) return <span key={index}>{space + token}</span>
        return (
          <span key={index}>
            {space}
            <span
              title={score.toFixed(3)}
              className="rounded px-1 py-0.5"
              style={{ backgroundColor: background(score, maxAbs) }}
            >
              {token}
            </span>
          </span>
        )
      })}
    </p>
  )
}
