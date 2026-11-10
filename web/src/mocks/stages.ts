// Sample data for locked views (stages 3-5). Shapes match the planned results,
// values are illustrative only and must never be presented as findings.
import type { Attribution } from "@/lib/api"

const WORDS = ["Not", "a", "bad", "film", ",", "but", "it", "never", "quite", "takes", "off", "."]

function attributions(scores: number[]): Attribution[] {
  return WORDS.map((word, index) => ({ word, importance: scores[index], segment: "text" }))
}

export const METHOD_SAMPLES: { method: string; attributions: Attribution[] }[] = [
  { method: "Integrated Gradients", attributions: attributions([0.3, 0, -0.5, 0.1, 0, 0.2, 0, 0.7, 0.3, -0.1, -0.2, 0]) },
  { method: "LIME", attributions: attributions([0.4, 0, -0.6, 0, 0, 0.1, 0, 0.6, 0.2, 0, -0.1, 0]) },
  { method: "SHAP", attributions: attributions([0.35, 0.02, -0.55, 0.05, 0, 0.15, 0, 0.65, 0.25, -0.05, -0.15, 0]) },
  { method: "Attention rollout", attributions: attributions([0.2, 0.1, 0.3, 0.25, 0.05, 0.15, 0.1, 0.3, 0.2, 0.15, 0.1, 0.05]) },
  { method: "Occlusion", attributions: attributions([0.5, 0, -0.4, 0, 0, 0.05, 0, 0.5, 0.1, 0, -0.1, 0]) },
  { method: "Gradient x wejście", attributions: attributions([0.2, 0.05, -0.3, 0.1, 0, 0.1, 0.05, 0.4, 0.2, -0.1, -0.1, 0]) },
  { method: "Losowe", attributions: attributions([0.1, -0.3, 0.2, 0.4, -0.1, 0, 0.3, -0.2, 0.1, 0.25, -0.15, 0.05]) },
]

export const COMP_SUFF_EXAMPLE = [
  { method: "IG", comp: 0.41, suff: 0.08 },
  { method: "LIME", comp: 0.44, suff: 0.06 },
  { method: "SHAP", comp: 0.46, suff: 0.05 },
  { method: "Rollout", comp: 0.22, suff: 0.21 },
  { method: "Losowe", comp: 0.09, suff: 0.33 },
]

export const AGGREGATION_ABLATION = [
  { aggregation: "suma", comp: 0.46 },
  { aggregation: "średnia", comp: 0.41 },
  { aggregation: "max |a|", comp: 0.43 },
]

export const IG_STEPS_ABLATION = [
  { steps: 10, delta: 0.21 },
  { steps: 20, delta: 0.09 },
  { steps: 50, delta: 0.03 },
  { steps: 100, delta: 0.012 },
  { steps: 300, delta: 0.004 },
]
