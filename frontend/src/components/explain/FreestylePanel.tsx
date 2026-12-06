import { useEffect, useState } from 'react'
import { getFreestyle, getJob, putFreestyle } from '../../api'
import { formatTime } from '../../format'
import type { FreestyleMarks, FreestyleSpan, Results, Span } from '../../types'

interface Props {
  jobId: string
  results: Results
  time: number
  duration: number
  onSeek(t: number): void
  /** Called once a re-score has finished, to reload the results. */
  onRescored(): void
}

const same = (a: Span, b: Span) => Math.abs(a.start - b.start) < 0.05 && Math.abs(a.end - b.end) < 0.05
const round = (t: number) => Math.round(t * 100) / 100

/**
 * Freestyle sections: detected ones (left out, or only suggested) and ones a person marks.
 * Every change is saved to <job>/freestyle.json and the job is re-scored.
 */
export default function FreestylePanel({ jobId, results, time, duration, onSeek, onRescored }: Props) {
  const [marks, setMarks] = useState<FreestyleMarks | null>(null)
  const [start, setStart] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const spans = results.freestyle_segments ?? []

  useEffect(() => {
    let cancelled = false
    getFreestyle(jobId).then((m) => !cancelled && setMarks(m)).catch((e) => !cancelled && setError(String(e)))
    return () => { cancelled = true }
  }, [jobId])

  async function apply(next: FreestyleMarks) {
    setBusy(true)
    setError(null)
    try {
      await putFreestyle(jobId, next)
      setMarks(next)
      for (;;) { // poses are cached, so this takes a second or two
        await new Promise((r) => setTimeout(r, 400))
        const s = await getJob(jobId)
        if (s.status === 'error') throw new Error(s.error ?? 'Re-scoring failed')
        if (s.status === 'done') break
      }
      onRescored()
    } catch (e) {
      setError(String(e))
    } finally {
      setBusy(false)
    }
  }

  if (!marks) return null

  const leaveOut = (sp: Span) => apply({ ...marks, marked: [...marks.marked, { start: sp.start, end: sp.end }] })
  const scoreAnyway = (sp: Span) =>
    apply({ ...marks, rejected_auto: [...marks.rejected_auto, { start: sp.start, end: sp.end }] })
  const unReject = (sp: Span) => apply({ ...marks, rejected_auto: marks.rejected_auto.filter((r) => !same(r, sp)) })
  const unMark = (sp: Span) => apply({ ...marks, marked: marks.marked.filter((m) => !same(m, sp)) })

  function addMark() {
    if (start === null) return
    const a = round(Math.min(start, time))
    const b = round(Math.min(duration || Math.max(start, time), Math.max(start, time)))
    setStart(null)
    if (b - a >= 0.2) leaveOut({ start: a, end: b })
  }

  function actionsFor(sp: FreestyleSpan) {
    const btn = 'rounded bg-zinc-800 px-2 py-0.5 text-xs text-zinc-200 hover:bg-zinc-700 disabled:opacity-40'
    if (sp.source === 'user') return <button disabled={busy} className={btn} onClick={() => unMark(sp)}>Score it again</button>
    if (sp.excluded) return <button disabled={busy} className={btn} onClick={() => scoreAnyway(sp)}>Not freestyle, score it</button>
    const rejected = marks!.rejected_auto.some((r) => r.start < sp.end && r.end > sp.start)
    return rejected
      ? <button disabled={busy} className={btn} onClick={() => unReject(sp)}>Leave out after all</button>
      : <button disabled={busy} className={btn} onClick={() => leaveOut(sp)}>It's freestyle, leave out</button>
  }

  const withFs = results.overall_score_with_freestyle

  return (
    <section className="space-y-3 rounded-xl border border-zinc-800 p-4">
      <div className="flex flex-wrap items-baseline gap-3">
        <h2 className="text-sm font-medium text-zinc-300">Freestyle sections</h2>
        <span className="text-xs text-zinc-500">
          Parts where matching the reference isn't expected are left out of the score.
          {withFs != null && results.overall_score != null &&
            ` Score ${Math.round(results.overall_score)} without them, ${Math.round(withFs)} with them.`}
        </span>
        <label className="ml-auto flex items-center gap-2 text-xs text-zinc-400">
          <input type="checkbox" checked={marks.auto_detect} disabled={busy}
            onChange={(e) => apply({ ...marks, auto_detect: e.target.checked })} />
          Detect automatically
        </label>
      </div>

      {spans.length === 0 ? (
        <p className="text-sm text-zinc-500">
          {marks.auto_detect ? 'No freestyle detected.' : 'Automatic detection is off.'} Mark a section below if
          part of this routine is freestyle.
        </p>
      ) : (
        <ul className="space-y-2">
          {spans.map((sp) => (
            <li key={`${sp.source}-${sp.start}`} className="flex flex-wrap items-start gap-x-3 gap-y-1 rounded-lg bg-zinc-900 px-3 py-2">
              <span className="mt-1.5 h-2 w-2 flex-none rounded-full"
                style={{ backgroundColor: '#a78bfa', opacity: sp.excluded ? 1 : 0.35 }} />
              <div className="min-w-0 flex-1 space-y-0.5">
                <div className="flex flex-wrap items-baseline gap-x-2">
                  <button onClick={() => onSeek(sp.start)} className="text-sm font-medium tabular-nums hover:underline">
                    {formatTime(sp.start)}–{formatTime(sp.end)}
                  </button>
                  <span className="text-[11px] uppercase tracking-wide text-zinc-500">
                    {sp.source === 'user' ? 'Marked by you' : 'Detected'} · {sp.excluded ? 'not scored' : 'suggestion, still scored'}
                    {sp.mean_score != null && ` · scored ${Math.round(sp.mean_score)} here`}
                  </span>
                </div>
                {sp.source === 'auto' && <p className="text-sm text-zinc-400">{sp.note}</p>}
              </div>
              <div className="flex-none">{actionsFor(sp)}</div>
            </li>
          ))}
        </ul>
      )}

      <div className="flex flex-wrap items-center gap-2 text-sm">
        {start === null ? (
          <button disabled={busy} onClick={() => setStart(time)}
            className="rounded bg-zinc-800 px-2.5 py-1 text-xs text-zinc-200 hover:bg-zinc-700 disabled:opacity-40">
            Mark freestyle: start at {formatTime(time)}
          </button>
        ) : (
          <>
            <span className="text-xs text-zinc-400">From {formatTime(start)} — play or seek to the end, then</span>
            <button disabled={busy || Math.abs(time - start) < 0.2} onClick={addMark}
              className="rounded bg-violet-500/20 px-2.5 py-1 text-xs text-violet-200 ring-1 ring-violet-400/40 hover:bg-violet-500/30 disabled:opacity-40">
              end at {formatTime(time)}
            </button>
            <button onClick={() => setStart(null)} className="text-xs text-zinc-500 hover:text-zinc-200">Cancel</button>
          </>
        )}
        {busy && <span className="flex items-center gap-2 text-xs text-zinc-400">Re-scoring…</span>}
        {error && <span className="text-xs text-red-400">{error}</span>}
      </div>
    </section>
  )
}
