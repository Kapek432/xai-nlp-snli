import type { ModelInput } from './api.ts'

export function defaultComparisonMethods(available: string[]): string[] {
  const preferred = ['ig','grad_x_input','attention_rollout','linear_weights','occlusion','random']
  const chosen = preferred.filter(method => available.includes(method)).slice(0,3)
  return chosen.length ? chosen : available.slice(0,1)
}

export function comparisonKey(model: string, input: ModelInput, methods: string[], faithfulness: boolean): string {
  return JSON.stringify([model,input.text ?? null,input.premise ?? null,input.hypothesis ?? null,[...methods].sort(),faithfulness])
}

interface ComparisonSnapshot {
  prediction: {model_id: string; run_id?: string | null; predicted_index: number}
  input: ModelInput
  include_faithfulness: boolean
  methods: {method: string; explanation: {model_id: string; run_id?: string | null; target_index?: number | null} | null}[]
}

export function comparisonMatches(result: ComparisonSnapshot, model: string, input: ModelInput, methods: string[], faithfulness: boolean): boolean {
  return comparisonKey(result.prediction.model_id,result.input,result.methods.map(row => row.method),result.include_faithfulness)
    === comparisonKey(model,input,methods,faithfulness)
    && result.methods.every(row => !row.explanation || (
      row.explanation.model_id === model && row.explanation.run_id === result.prediction.run_id
      && row.explanation.target_index === result.prediction.predicted_index
    ))
}

/** Complete source-word attributions delimit the retained prefix in each segment. */
export function visibleComparisonText(text: string, attrs: {segment: string | null; end?: number | null}[], segment: string, truncated: boolean): {visible: string; hidden: string} {
  if (!truncated) return {visible:text,hidden:''}
  const chars = Array.from(text)
  const end = Math.min(chars.length,Math.max(0,...attrs.filter(a => a.segment === segment && Number.isInteger(a.end)).map(a => a.end ?? 0)))
  return {visible:chars.slice(0,end).join(''),hidden:chars.slice(end).join('')}
}

export function comparisonBudget(parameters: Record<string,unknown>): string {
  const parts = []
  if (typeof parameters.n_steps === 'number') parts.push(`${parameters.n_steps} kroków integracji`)
  if (typeof parameters.num_samples === 'number') parts.push(`${parameters.num_samples} perturbacji`)
  if (typeof parameters.max_evals === 'number') parts.push(`budżet ${parameters.max_evals} ocen`)
  if (typeof parameters.seed === 'number') parts.push(`seed metody ${parameters.seed}`)
  return parts.join('; ') || 'Metoda deterministyczna'
}
