export const fixed = (value: number, digits = 2): string => value.toFixed(digits)

export function modelProbability(probability: number): string {
  const percent = probability * 100
  if (percent > 0 && percent < 0.01) return '<0,01%'
  if (percent < 100 && percent > 99.99) return '>99,99%'
  return percent.toLocaleString('pl-PL', { maximumFractionDigits: 2 }) + '%'
}
