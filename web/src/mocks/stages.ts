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

export const K_PERCENTS = [1, 5, 10, 20, 50]

export const FAITHFULNESS_CURVES = K_PERCENTS.map((k, index) => ({
  k: `${k}%`,
  IG: [0.08, 0.2, 0.31, 0.45, 0.62][index],
  LIME: [0.1, 0.23, 0.34, 0.47, 0.63][index],
  SHAP: [0.11, 0.25, 0.36, 0.5, 0.66][index],
  Rollout: [0.04, 0.1, 0.16, 0.27, 0.44][index],
  Losowe: [0.01, 0.04, 0.08, 0.15, 0.3][index],
}))

export const METHOD_TIMES = [
  { method: "Attention rollout", ms: 4 },
  { method: "Gradient x wejście", ms: 9 },
  { method: "Integrated Gradients (m=50)", ms: 120 },
  { method: "Occlusion", ms: 160 },
  { method: "LIME (500 próbek)", ms: 950 },
  { method: "SHAP (200 ewaluacji)", ms: 1400 },
]

export const HYPOTHESIS_SHARE = [
  { method: "IG", mh: 0.58, normalized: 0.64 },
  { method: "LIME", mh: 0.61, normalized: 0.67 },
  { method: "SHAP", mh: 0.6, normalized: 0.66 },
  { method: "Rollout", mh: 0.47, normalized: 0.52 },
]

export const INTERVENTION_BY_LABEL = [
  { label: "entailment", unchanged: 0.18, auroc: 0.71 },
  { label: "neutral", unchanged: 0.46, auroc: 0.58 },
  { label: "contradiction", unchanged: 0.62, auroc: 0.55 },
]

export const EASY_HARD = [
  { group: "łatwe (hyp-only pewny)", accuracy: 0.91, mh: 0.66 },
  { group: "trudne", accuracy: 0.72, mh: 0.49 },
]

export const ESNLI_AGREEMENT = [
  { method: "IG", precision: 0.48, recall: 0.52, f1: 0.5, iou: 0.34 },
  { method: "LIME", precision: 0.51, recall: 0.49, f1: 0.5, iou: 0.35 },
  { method: "SHAP", precision: 0.53, recall: 0.51, f1: 0.52, iou: 0.36 },
  { method: "Rollout", precision: 0.36, recall: 0.4, f1: 0.38, iou: 0.24 },
  { method: "Losowe", precision: 0.18, recall: 0.2, f1: 0.19, iou: 0.11 },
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
