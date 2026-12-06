import type { Results } from '../../types'
import ReasonList from './ReasonList'
import { actionable } from './reasons'

/** Recurring problems across the whole video, said once instead of in every moment.
 * Only what needs work: the time shift and mirroring already show as chips above the video. */
export default function WholeVideoNotes({ results }: { results: Results }) {
  const notes = actionable(results.explanation?.reasons ?? []).filter((r) => r.kind !== 'limbs' && r.kind !== 'freestyle')
  if (!notes.length) return null
  return (
    <section className="space-y-2">
      <h2 className="text-[10px] font-bold uppercase tracking-[2px] text-[#7864c8]">Across the whole video</h2>
      <ReasonList reasons={notes} />
    </section>
  )
}
