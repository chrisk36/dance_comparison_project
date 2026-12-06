import type { Reason } from '../../types'

/** Reasons the user can act on; "not penalised" notes stay out of the way. */
export function actionable(reasons: Reason[]): Reason[] {
  return reasons.filter((r) => r.severity !== 'info')
}
