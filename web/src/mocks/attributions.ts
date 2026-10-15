import type { Attribution } from "@/lib/api"

// Sample data for locked views only; not produced by any model.
export const SAMPLE_SENTENCE = "Not a bad film, but it never quite takes off."

export const SAMPLE_ATTRIBUTIONS: Attribution[] = [
  { word: "never", importance: 0.62, segment: "text" },
  { word: "bad", importance: -0.48, segment: "text" },
  { word: "Not", importance: 0.41, segment: "text" },
  { word: "quite", importance: 0.22, segment: "text" },
  { word: "takes", importance: -0.12, segment: "text" },
  { word: "film", importance: 0.05, segment: "text" },
]
