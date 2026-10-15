import { api, type ExplanationOut, type ModelInput, type Prediction } from "@/lib/api"

export interface RunResult {
  prediction: Prediction
  explanation: ExplanationOut | null
}

/** Predict, and explain too when a live explanation method is selected. */
export async function runModel(
  modelId: string,
  input: ModelInput,
  method: string | null,
  topK: number,
): Promise<RunResult> {
  const [prediction, explanation] = await Promise.all([
    api.predict(modelId, input),
    method ? api.explain(modelId, method, input, topK) : Promise.resolve(null),
  ])
  return { prediction, explanation }
}
