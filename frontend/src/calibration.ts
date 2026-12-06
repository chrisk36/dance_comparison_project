import type { Calibration, RatingLabel } from './types'

export const RATING_LABEL: Record<RatingLabel, string> = { good: 'Good', similar: 'Similar', different: 'Different' }

export const RATING_STYLE: Record<RatingLabel, string> = {
  good: 'bg-green-500/15 text-green-300 ring-green-500/40',
  similar: 'bg-amber-500/15 text-amber-300 ring-amber-500/40',
  different: 'bg-red-500/15 text-red-300 ring-red-500/40',
}

/** Score -> good / similar / different using the fitted (or default) score bands. */
export function verdict(score: number, cal: Calibration): RatingLabel {
  const { different_below, good_from } = cal.score_bands
  if (score < different_below) return 'different'
  return score >= good_from ? 'good' : 'similar'
}

/** One line on where the bands come from, so a provisional verdict is never presented as settled. */
export function calibrationNote(cal: Calibration): string {
  const n = cal.n_human_pairs
  const src = `${n} human-rated pair${n === 1 ? '' : 's'}`
  if (cal.provisional) return `Provisional: ${cal.provisional_reasons.join('; ') || `based on ${src}`}`
  const acc = cal.balanced_accuracy != null ? `, ${Math.round(cal.balanced_accuracy * 100)}% balanced accuracy` : ''
  return `Calibrated on ${src}${acc}`
}
