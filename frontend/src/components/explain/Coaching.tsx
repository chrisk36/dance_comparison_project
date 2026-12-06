import { useEffect, useMemo, useRef, useState } from 'react'
import type { Coaching, Fact, MomentAdvice, Tip } from '../../types'
import { factIndex } from './factIndex'
import type { CoachingHandle } from './useCoaching'

/** A tip with the measured facts it cites, one click away. */
export function TipItem({ tip, facts }: { tip: Tip; facts: Record<string, Fact> }) {
  const [open, setOpen] = useState(false)
  const cited = tip.fact_ids.map((id) => facts[id]).filter(Boolean)
  return (
    <li className="space-y-1">
      <p className="whitespace-pre-line text-sm text-ink">{tip.text}</p>
      {cited.length > 0 && (
        <button onClick={() => setOpen((o) => !o)} className="text-[11px] uppercase tracking-wide text-slate-400 hover:text-slate-600">
          {open ? 'Hide' : 'Based on'} {cited.length} measured fact{cited.length > 1 ? 's' : ''}
        </button>
      )}
      {open && (
        <ul className="space-y-0.5 border-l border-slate-200 pl-3">
          {cited.map((f) => (
            <li key={f.id} className="text-xs text-slate-500">
              {f.text}{f.caveat && <span className="ml-1 text-amber-600">(caveat)</span>}
            </li>
          ))}
        </ul>
      )}
    </li>
  )
}

export function SourceNote({ c }: { c: Coaching }) {
  const label = c.source === 'rules' ? 'Rule-based tips from the measured facts'
    : `Written by Claude (${c.model}) from the measured facts${c.source === 'claude+rules' ? ', with some rule-based tips' : ''}`
  return (
    <div className="space-y-0.5 text-xs text-slate-400">
      <div>{label}. Every tip is checked against the facts it cites.</div>
      {c.notes.map((n) => <div key={n}>{n}</div>)}
      {c.rejected.length > 0 && <div>{c.rejected.length} ungrounded suggestion{c.rejected.length > 1 ? 's were' : ' was'} dropped.</div>}
    </div>
  )
}

/** Overall summary and priorities. Coaching is generated on first view, so there is no button to find. */
export function CoachOverview({ coaching }: { coaching: CoachingHandle }) {
  const { state, error, generate } = coaching
  const done = state?.status === 'done' ? state : null
  const facts = useMemo(() => (done ? factIndex(done.coaching) : {}), [done])
  const asked = useRef(false)
  // Write coaching on first view, and rewrite it once after a re-score (the moments may have changed).
  const stale = state?.status === 'done' && state.stale
  useEffect(() => {
    if ((state?.status === 'none' || stale) && !asked.current) {
      asked.current = true
      void generate(false)
    }
  }, [state, stale, generate])
  const btn = 'rounded-md bg-brand px-2.5 py-1 text-xs font-medium text-white'

  if (error || state?.status === 'error') {
    return (
      <div className="space-y-2 text-sm text-red-600">
        <p>{state?.status === 'error' ? state.error : error}</p>
        <button className={btn} onClick={() => generate(true)}>Try again</button>
      </div>
    )
  }
  if (!done) {
    return (
      <div className="space-y-2" aria-busy>
        <div className="text-xs text-slate-400">Writing your coaching…</div>
        {[90, 75, 60].map((w) => <div key={w} className="h-3 animate-pulse rounded bg-slate-100" style={{ width: `${w}%` }} />)}
      </div>
    )
  }
  return (
    <div className="space-y-3">
      {done.stale && (
        <div className="flex flex-wrap items-center gap-2 rounded-lg bg-amber-500/10 px-3 py-2 text-xs text-amber-700">
          Re-scored since this was written.
          <button className={btn} onClick={() => generate(false)}>Update</button>
        </div>
      )}
      <p className="text-sm leading-relaxed text-ink">{done.coaching.summary}</p>
      {done.coaching.priorities.length > 0 && (
        <div className="space-y-2">
          <h3 className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Work on first</h3>
          <ol className="list-decimal space-y-3 pl-5 marker:text-slate-400">
            {done.coaching.priorities.map((t, i) => <TipItem key={i} tip={t} facts={facts} />)}
          </ol>
        </div>
      )}
      <details className="text-xs text-slate-400">
        <summary className="cursor-pointer hover:text-slate-600">Where this comes from</summary>
        <div className="mt-1 space-y-2">
          <SourceNote c={done.coaching} />
          {!done.stale && <button onClick={() => generate(true)} className="underline hover:text-ink">Regenerate</button>}
        </div>
      </details>
    </div>
  )
}

/** The coach's tips for one flagged moment (shown inside the moment view). */
export function MomentCoaching({ coaching, moment }: { coaching: CoachingHandle; moment: number }) {
  const done = coaching.state?.status === 'done' ? coaching.state : null
  const facts = useMemo(() => (done ? factIndex(done.coaching) : {}), [done])
  const advice: MomentAdvice | undefined = done?.coaching.moments.find((m) => m.moment === moment)
  // After a re-score the moments are renumbered: outdated tips could describe a different moment.
  if (!advice || done?.stale) return null
  return (
    <div className="space-y-2 rounded-lg bg-brand/5 p-3 ring-1 ring-brand/20">
      <h3 className="text-xs uppercase tracking-wide text-brand">
        Coach: {advice.headline}
      </h3>
      <ul className="space-y-2">
        {advice.tips.map((t, i) => <TipItem key={i} tip={t} facts={facts} />)}
      </ul>
    </div>
  )
}
