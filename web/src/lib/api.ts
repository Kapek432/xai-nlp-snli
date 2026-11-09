export type FeatureStatus = "live" | "locked"
export type Task = "sst2" | "snli" | "polemo2" | "cdsc_e"
export type TaskType = "sentiment" | "nli"
export type Language = "en" | "pl"

export interface DatasetInfo {
  id: Task
  title: string
  task_type: TaskType
  language: Language
  labels: string[]
  source: string
  has_rationales: boolean
}

export interface DatasetMetadata {
  dataset_id: Task
  task_type: TaskType
  language: Language
}
export type Segment = "text" | "premise" | "hypothesis" | null

export interface Stage {
  id: number
  title: string
  meeting: string
  status: "done" | "current" | "planned"
}

export interface Feature {
  id: string
  stage: number
  status: FeatureStatus
  title: string
  description: string
}

export interface Capabilities {
  stages: Stage[]
  features: Feature[]
}

export interface ModelInfo extends DatasetMetadata {
  id: string
  task: Task
  family: string
  title: string
  feature: string
  stage: number
  status: FeatureStatus
  available: boolean
  hypothesis_only: boolean
  train_hint: string
}

export interface MethodInfo {
  id: string
  title: string
  description: string
  feature: string
  stage: number
  status: FeatureStatus
  families: string[]
}

export interface SnliExample {
  premise: string
  hypothesis: string
}

export interface Examples {
  sst2: string[]
  snli: SnliExample[]
  polemo2: string[]
  cdsc_e: SnliExample[]
}

export interface ModelInput {
  text?: string
  premise?: string
  hypothesis?: string
}

export interface Prediction extends DatasetMetadata {
  run_id?: string | null
  model_id: string
  task: Task
  labels: string[]
  probabilities: number[]
  predicted_index: number
  predicted_label: string
  input_coverage?: { total_tokens: number; retained_tokens: number; truncated: boolean } | null
}

export interface Attribution {
  word: string
  importance: number
  segment: Segment
  kind?: "token" | "feature"
  /** Half-open Unicode code-point offsets in the original segment. */
  start?: number | null
  end?: number | null
}

export interface ExplanationOut {
  run_id?: string | null
  model_id: string
  method: string
  predicted_label: string
  target_index?: number | null
  parameters?: Record<string, unknown>
  input_coverage?: { truncated: boolean; total_tokens?: number; retained_tokens?: number; total_words?: number; retained_words?: number } | null
  attributions: Attribution[]
}

export type RemovalStrategy = "delete" | "mask"

export interface FaithfulnessPoint {
  k_percent: number
  selected_n: number
  visible_n: number
  comprehensiveness: number
  sufficiency: number
  target_index: number
  removal: string
  ranking: string
}

export interface ComparisonMethod {
  method: string
  explanation: ExplanationOut | null
  explanation_seconds: number
  error: string | null
  faithfulness: FaithfulnessPoint[]
  faithfulness_error: string | null
}

export interface ComparisonResult {
  prediction: Prediction
  input: ModelInput
  include_faithfulness: boolean
  removal?: RemovalStrategy
  methods: ComparisonMethod[]
}

export interface MetricRow extends DatasetMetadata {
  run_id?: string | null
  model: string
  display_name?: string | null
  task: Task
  family: string
  hypothesis_only: boolean
  split: string
  accuracy: number
  f1_macro: number
  f1_weighted: number
  n: number
  seed?: number | null
}

export interface Figure {
  name: string
  title: string
  url: string
  language: Language
  stage?: number
  dataset_ids: string[]
}

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

function errorMessage(detail: unknown): string {
  if (typeof detail === "string") return detail
  if (detail && typeof detail === "object" && "message" in detail) {
    return String((detail as { message: unknown }).message)
  }
  if (Array.isArray(detail)) return "Niepoprawne dane wejściowe."
  return "Nieznany błąd API."
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
    })
  } catch {
    throw new ApiError(0, "Brak połączenia z API. Uruchom: uv run uvicorn api.main:app --reload")
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new ApiError(response.status, errorMessage(body.detail))
  }
  return response.json() as Promise<T>
}

export const api = {
  datasets: () => request<DatasetInfo[]>("/api/datasets"),
  capabilities: () => request<Capabilities>("/api/capabilities"),
  models: () => request<ModelInfo[]>("/api/models"),
  methods: () => request<MethodInfo[]>("/api/methods"),
  examples: () => request<Examples>("/api/examples"),
  metrics: () => request<MetricRow[]>("/api/metrics"),
  figures: () => request<Figure[]>("/api/figures"),
  predict: (modelId: string, input: ModelInput) =>
    request<Prediction>("/api/predict", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, ...input }),
    }),
  compare: (modelId: string, input: ModelInput, methods: string[], includeFaithfulness: boolean, removal: RemovalStrategy = "delete") =>
    request<ComparisonResult>("/api/compare", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, ...input, methods, include_faithfulness: includeFaithfulness, removal }),
    }),
  explain: (modelId: string, method: string, input: ModelInput, topK: number) =>
    request<ExplanationOut>("/api/explain", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, method, top_k: topK, ...input }),
    }),
}
