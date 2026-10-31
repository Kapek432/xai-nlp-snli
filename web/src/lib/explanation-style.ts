/** Attention and random rankings do not express support for the predicted class. */
export function explanationLegend(method: string): string {
  if (method === 'attention_rollout') return 'Niebieski pokazuje rozkład uwagi modelu. Nie określa, czy słowo wspiera przewidzianą klasę.'
  if (method === 'random') return 'Losowe ważności służą jako punkt odniesienia. Nie są dowodem wpływu słów na decyzję modelu.'
  return 'Zielony wspiera przewidzianą klasę, czerwony działa przeciw. N-gramy są tylko na wykresie.'
}

export function attributionColor(score: number, maxAbs: number, method = ''): string {
  const alpha = (0.15 + 0.6 * Math.min(1, Math.abs(score) / Math.max(maxAbs, 1e-9))).toFixed(2)
  const rgb = method === 'attention_rollout' ? '37, 99, 235'
    : method === 'random' ? '107, 114, 128'
    : score >= 0 ? '22, 163, 74' : '220, 38, 38'
  return `rgba(${rgb}, ${alpha})`
}
