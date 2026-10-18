/** Selection uses explicit metadata; dataset identifiers are opaque. */
export function datasetsFor<T extends { language: string; task_type: string }>(
  datasets: T[], language: string, taskType: string,
): T[] {
  return datasets.filter(d => d.language === language && d.task_type === taskType)
}

export function modelsForDataset<T extends { dataset_id: string }>(models: T[], datasetId: string): T[] {
  return models.filter(m => m.dataset_id === datasetId)
}

export function predictionMatchesModel(
  prediction: { model_id: string; dataset_id: string },
  model: { id: string; dataset_id: string },
): boolean {
  return prediction.model_id === model.id && prediction.dataset_id === model.dataset_id
}

const LABELS: Record<string, string> = {
  negative: "Negatywna", positive: "Pozytywna", neutral: "Neutralna", ambiguous: "Ambiwalentna",
  entailment: "Wynikanie", contradiction: "Sprzeczność",
}
export const labelText = (label: string): string => LABELS[label] ?? label
