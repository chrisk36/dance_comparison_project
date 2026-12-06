import type { Calibration, RatingLabel } from './types'

export const RATING_LABEL: Record<RatingLabel, string> = { good: 'Good', similar: 'Similar', different: 'Different' }

export const RATING_STYLE: Record<RatingLabel, string> = {
  good: 'bg-green-500/15 text-green-700 ring-green-500/40',
  similar: 'bg-amber-500/15 text-amber-700 ring-amber-500/40',
  different: 'bg-red-500/15 text-red-700 ring-red-500/40',
}

/** Score -> good / similar / different using the fitted (or default) score bands. */
export function verdict(score: number, cal: Calibration): RatingLabel {
  const { different_below, good_from } = cal.score_bands
  if (score < different_below) return 'different'
  return score >= good_from ? 'good' : 'similar'
}
