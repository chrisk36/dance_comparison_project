import { useEffect, useState } from 'react'
import { getAnnotations, putAnnotation } from '../../api'
import { RATING_LABEL, RATING_STYLE } from '../../calibration'
import { formatTime } from '../../format'
import type { Annotation, Calibration, Moment, PairAnnotations, RatingLabel, Segment } from '../../types'

const NAME_KEY = 'dancecv.annotator'
const LABELS: RatingLabel[] = ['good', 'similar', 'different']
const MOMENT_HALF_S = 0.5

interface Props {
  jobId: string
  segments: Segment[]
  calibration: Calibration | null
  time: number
  duration: number
  onSeek(t: number): void
}

type Verdict = 'correct' | 'false_alarm'
const key = (m: Moment) => `${m.start.toFixed(3)}-${m.end.toFixed(3)}`

/**
 * Rate this comparison for the calibration set (calibration/labels.json): an overall
 * good / similar / different label, plus which flags were right and which moments were missed.
 */
export default function AnnotationPanel({ jobId, segments, calibration, time, duration, onSeek }: Props) {
  const [annotator, setAnnotator] = useState(() => localStorage.getItem(NAME_KEY) ?? '')
  const [label, setLabel] = useState<RatingLabel | null>(null)
  const [notes, setNotes] = useState('')
  const [description, setDescription] = useState('')
  const [reviewed, setReviewed] = useState(false)
  const [moments, setMoments] = useState<Moment[]>([])
  const [verdicts, setVerdicts] = useState<Record<string, Verdict>>({})
  const [pair, setPair] = useState<PairAnnotations | null>(null)
  const [state, setState] = useState<'idle' | 'saving' | 'saved' | 'dirty'>('idle')
  const [error, setError] = useState<string | null>(null)

  // Fill the form with this annotator's saved rating, if there is one.
  function applySaved(p: PairAnnotations | null, name: string) {
    const mine = p?.annotations.find((x) => x.annotator.toLowerCase() === name.trim().toLowerCase())
    if (!mine) return
    setLabel(mine.label)
    setNotes(mine.notes)
    setReviewed(mine.reviewed_full_video)
    setMoments(mine.moments)
    setVerdicts(Object.fromEntries(mine.segment_feedback.map((f) => [key(f), f.verdict])))
    setState('saved')
  }

  // Load everyone's ratings for this job.
  useEffect(() => {
    let cancelled = false
    getAnnotations(jobId).then((p) => {
      if (cancelled) return
      setPair(p)
      setDescription(p.description)
      applySaved(p, localStorage.getItem(NAME_KEY) ?? '')
    }).catch((e) => !cancelled && setError(String(e)))
    return () => { cancelled = true }
  }, [jobId])

  const touch = () => state !== 'idle' && setState('dirty')

  async function save() {
    if (!label || !annotator.trim()) return
    localStorage.setItem(NAME_KEY, annotator.trim())
    setState('saving')
    setError(null)
    const ann: Annotation & { description: string } = {
      annotator: annotator.trim(), label, notes, reviewed_full_video: reviewed, moments, description,
      segment_feedback: segments.filter((s) => verdicts[key(s)])
        .map((s) => ({ start: s.start, end: s.end, verdict: verdicts[key(s)] })),
    }
    try {
      setPair(await putAnnotation(jobId, ann))
      setState('saved')
    } catch (e) {
      setError(String(e))
      setState('dirty')
    }
  }

  function addMoment() {
    const m = { start: Math.max(0, time - MOMENT_HALF_S), end: Math.min(duration || time + MOMENT_HALF_S, time + MOMENT_HALF_S) }
    setMoments((ms) => [...ms, { start: +m.start.toFixed(2), end: +m.end.toFixed(2) }].sort((a, b) => a.start - b.start))
    touch()
  }

  const others = pair?.annotations.filter((a) => a.annotator.toLowerCase() !== annotator.trim().toLowerCase()) ?? []

  return (
    <section className="space-y-4 rounded-xl border border-zinc-800 p-4">
      <div className="flex flex-wrap items-baseline gap-3">
        <h2 className="text-sm font-medium text-zinc-300">Rate this comparison</h2>
        <span className="text-xs text-zinc-500">
          Your rating goes into the calibration set used to set the verdict bands and the flag threshold.
          Rate before reading the score if you can.
        </span>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <div className="space-y-3">
          <label className="block text-sm">
            <span className="text-zinc-400">Your name</span>
            <input value={annotator} onChange={(e) => { setAnnotator(e.target.value); touch() }} maxLength={60}
              onBlur={() => applySaved(pair, annotator)}
              placeholder="e.g. natalie" className="mt-1 block w-full rounded-md bg-zinc-800 px-2 py-1.5" />
          </label>
          <div className="space-y-1.5">
            <span className="text-sm text-zinc-400">Overall, the comparison dance is…</span>
            <div className="grid grid-cols-3 gap-2">
              {LABELS.map((l) => (
                <button key={l} onClick={() => { setLabel(l); touch() }}
                  className={`rounded-lg px-3 py-2 text-sm font-medium ring-1 transition ${
                    label === l ? RATING_STYLE[l] : 'bg-zinc-900 text-zinc-400 ring-zinc-800 hover:bg-zinc-800'}`}>
                  {RATING_LABEL[l]}
                </button>
              ))}
            </div>
            {calibration && (
              <p className="min-h-10 text-xs text-zinc-500">
                {label ? calibration.guidelines[label] : 'Pick the closest: Good, Similar, or Different.'}
              </p>
            )}
          </div>
          <label className="block text-sm">
            <span className="text-zinc-400">Pair description</span>
            <input value={description} onChange={(e) => { setDescription(e.target.value); touch() }}
              placeholder="e.g. K-Beats cover 3, mirrored, arm-heavy"
              className="mt-1 block w-full rounded-md bg-zinc-800 px-2 py-1.5" />
          </label>
          <label className="block text-sm">
            <span className="text-zinc-400">Notes</span>
            <textarea value={notes} onChange={(e) => { setNotes(e.target.value); touch() }} rows={2} maxLength={2000}
              className="mt-1 block w-full rounded-md bg-zinc-800 px-2 py-1.5" />
          </label>
        </div>

        <div className="space-y-3">
          <div className="space-y-1.5">
            <span className="text-sm text-zinc-400">Were the flagged moments right?</span>
            {segments.length === 0 && <p className="text-xs text-zinc-500">Nothing was flagged.</p>}
            <ul className="space-y-1">
              {segments.map((s) => {
                const v = verdicts[key(s)]
                const set = (x: Verdict) => { // click again to clear
                  setVerdicts((vs) => {
                    const next = { ...vs }
                    if (next[key(s)] === x) delete next[key(s)]
                    else next[key(s)] = x
                    return next
                  })
                  touch()
                }
                return (
                  <li key={key(s)} className="flex items-center gap-2 text-sm">
                    <button onClick={() => onSeek(s.start)} className="w-28 text-left tabular-nums text-zinc-300 hover:underline">
                      {formatTime(s.start)}–{formatTime(s.end)}
                    </button>
                    <button onClick={() => set('correct')}
                      className={`rounded px-2 py-0.5 text-xs ${v === 'correct' ? 'bg-red-500/20 text-red-300' : 'bg-zinc-800 text-zinc-400'}`}>
                      Really off
                    </button>
                    <button onClick={() => set('false_alarm')}
                      className={`rounded px-2 py-0.5 text-xs ${v === 'false_alarm' ? 'bg-green-500/20 text-green-300' : 'bg-zinc-800 text-zinc-400'}`}>
                      Looks fine
                    </button>
                  </li>
                )
              })}
            </ul>
          </div>
          <div className="space-y-1.5">
            <div className="flex items-center gap-2">
              <span className="text-sm text-zinc-400">Missed moments</span>
              <button onClick={addMoment} className="rounded bg-zinc-800 px-2 py-0.5 text-xs text-zinc-200 hover:bg-zinc-700">
                + Mark {formatTime(time)} as off
              </button>
            </div>
            <ul className="flex flex-wrap gap-1.5">
              {moments.map((m, i) => (
                <li key={i} className="flex items-center gap-1 rounded bg-zinc-800 px-2 py-0.5 text-xs tabular-nums">
                  <button onClick={() => onSeek(m.start)} className="hover:underline">
                    {formatTime(m.start)}–{formatTime(m.end)}
                  </button>
                  <button aria-label="remove" onClick={() => { setMoments((ms) => ms.filter((_, j) => j !== i)); touch() }}
                    className="text-zinc-500 hover:text-zinc-200">×</button>
                </li>
              ))}
            </ul>
          </div>
          <label className="flex items-start gap-2 text-sm text-zinc-400">
            <input type="checkbox" checked={reviewed} onChange={(e) => { setReviewed(e.target.checked); touch() }}
              className="mt-1" />
            <span>I watched the whole video and marked everything that's off. Unmarked parts count as in sync
              when tuning the flag threshold.</span>
          </label>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <button onClick={save} disabled={!label || !annotator.trim() || state === 'saving'}
          className="rounded-lg bg-zinc-100 px-4 py-1.5 text-sm font-medium text-zinc-900 disabled:opacity-40">
          {state === 'saving' ? 'Saving…' : 'Save rating'}
        </button>
        {state === 'saved' && <span className="text-xs text-green-400">Saved to the calibration set</span>}
        {state === 'dirty' && <span className="text-xs text-amber-400">Unsaved changes</span>}
        {error && <span className="text-xs text-red-400">{error}</span>}
        {others.length > 0 && (
          <span className="ml-auto text-xs text-zinc-500">
            Also rated by {others.map((a) => `${a.annotator} (${RATING_LABEL[a.label].toLowerCase()})`).join(', ')}
          </span>
        )}
      </div>
    </section>
  )
}
