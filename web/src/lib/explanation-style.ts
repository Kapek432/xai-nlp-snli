/** Attention and random rankings do not express support for the predicted class. */
export function explanationLegend(method: string): string {
  if (method === 'attention_rollout') return 'Niebieski pokazuje rozkład uwagi modelu. Nie określa, czy słowo wspiera przewidzianą klasę.'
  if (method === 'random') return 'Losowe ważności służą jako punkt odniesienia. Nie są dowodem wpływu słów na decyzję modelu.'
  return 'Zielony wspiera przewidzianą klasę, czerwony działa przeciw.'
}

export function attributionColor(score: number, maxAbs: number, method = ''): string {
  if (score === 0 || maxAbs <= 0) return 'transparent'
  const relative = Math.min(1, Math.abs(score) / maxAbs)
  const alpha = (0.12 + 0.66 * Math.sqrt(relative)).toFixed(2)
  const rgb = method === 'attention_rollout' ? '37, 99, 235'
    : method === 'random' ? '107, 114, 128'
    : score >= 0 ? '22, 163, 74' : '220, 38, 38'
  return `rgba(${rgb}, ${alpha})`
}

export function attributionScale(attributions: readonly { importance: number }[]): number {
  return attributions.reduce((max, { importance }) => Math.max(max, Math.abs(importance)), 0)
}

export function formatAttribution(value: number): string {
  return Number(value.toPrecision(4)).toString()
}
