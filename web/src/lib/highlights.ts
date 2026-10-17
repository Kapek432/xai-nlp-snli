import type { Attribution, Segment } from "./api.ts"

export interface HighlightPart {
  text: string
  score?: number
}

/** Preserve source text; token scores use positions, TF-IDF features use lexical matches. */
export function highlightParts(
  text: string, attributions: Attribution[], segment: Segment,
): HighlightPart[] {
  const characters = Array.from(text)
  const scores: (number | undefined)[] = Array(characters.length).fill(undefined)
  for (const item of attributions) {
    if (item.segment !== null && item.segment !== segment) continue
    if ((item.kind ?? "feature") === "feature") {
      if (item.word.includes(" ")) continue
      for (const match of text.matchAll(/[\p{L}\p{N}_]+/gu)) {
        if (match[0].toLowerCase() !== item.word.toLowerCase()) continue
        const start = Array.from(text.slice(0, match.index)).length
        scores.fill(item.importance, start, start + Array.from(match[0]).length)
      }
    } else if (
      Number.isInteger(item.start) && Number.isInteger(item.end) &&
      item.start! >= 0 && item.end! > item.start! && item.end! <= characters.length
    ) {
      scores.fill(item.importance, item.start!, item.end!)
    }
  }
  const parts: HighlightPart[] = []
  for (let i = 0; i < characters.length; i++) {
    const previous = parts[parts.length - 1]
    if (previous && previous.score === scores[i]) previous.text += characters[i]
    else parts.push(scores[i] === undefined
      ? { text: characters[i] } : { text: characters[i], score: scores[i] })
  }
  return parts
}
