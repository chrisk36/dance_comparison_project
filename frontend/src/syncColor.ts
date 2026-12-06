// Score -> colour mapping. One place for the palette so it can be restyled freely.
// The thresholds come from the results (dancecv.config.Params), never from here.
import type { Results } from './types'

export type SyncLevel = 'good' | 'ok' | 'bad' | 'none' | 'freestyle'

/** good_score and flag_threshold as the job was scored. */
export type Thresholds = Pick<Results['params'], 'good_score' | 'flag_threshold'>

export const LEVEL_COLOR: Record<SyncLevel, string> = {
  good: '#22c55e', // green-500
  ok: '#f59e0b', // amber-500
  bad: '#ef4444', // red-500
  none: '#52525b', // zinc-600
  freestyle: '#a78bfa', // violet-400
}

export const LEVEL_LABEL: Record<SyncLevel, string> = {
  good: 'In sync',
  ok: 'Close',
  bad: 'Out of sync',
  none: 'No dancer',
  freestyle: 'Freestyle (not scored)',
}

/** Scores >= good_score are "good"; between flag_threshold and good_score "ok"; below, "bad". */
export function scoreToLevel(score: number | null, t: Thresholds): SyncLevel {
  if (score === null || Number.isNaN(score)) return 'none'
  if (score >= t.good_score) return 'good'
  if (score >= t.flag_threshold) return 'ok'
  return 'bad'
}

export function scoreToColor(score: number | null, t: Thresholds): string {
  return LEVEL_COLOR[scoreToLevel(score, t)]
}
