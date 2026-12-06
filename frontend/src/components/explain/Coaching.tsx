import { useMemo, useState } from 'react'
import type { Coaching, Fact, MomentAdvice, Tip } from '../../types'
import type { CoachingHandle } from './useCoaching'

function factIndex(c: Coaching): Record<string, Fact> {
  const all = [...c.facts.overall, ...c.facts.moments.flatMap((m) => m.facts)]
  return Object.fromEntries(all.map((f) => [f.id, f]))
}

/** A tip with the measured facts it cites, one click away. */
function TipItem({ tip, facts }: { tip: Tip; facts: Record<string, Fact> }) {
  const [open, setOpen] = useState(false)
  const cited = tip.fact_ids.map((id) => facts[id]).filter(Boolean)
  return (
    <li className="space-y-1">
      <p className="text-sm text-zinc-200">{tip.text}</p>
      {cited.length > 0 && (
        <button onClick={() => setOpen((o) => !o)} className="text-[11px] uppercase tracking-wide text-zinc-500 hover:text-zinc-300">
          {open ? 'Hide' : 'Based on'} {cited.length} measured fact{cited.length > 1 ? 's' : ''}
        </button>
      )}
      {open && (
        <ul className="space-y-0.5 border-l border-zinc-700 pl-3">
          {cited.map((f) => (
            <li key={f.id} className="text-xs text-zinc-400">
              {f.text}{f.caveat && <span className="ml-1 text-amber-400">(caveat)</span>}
            </li>
          ))}
        </ul>
      )}
    </li>
  )
}

function SourceNote({ c }: { c: Coaching }) {
  const label = c.source === 'rules' ? 'Rule-based tips from the measured facts'
    : `Written by Claude (${c.model}) from the measured facts${c.source === 'claude+rules' ? ', with some rule-based tips' : ''}`
  return (
    <div className="space-y-0.5 text-xs text-zinc-500">
      <div>{label}. Every tip is checked against the facts it cites.</div>
      {c.notes.map((n) => <div key={n}>{n}</div>)}
      {c.rejected.length > 0 && <div>{c.rejected.length} ungrounded suggestion{c.rejected.length > 1 ? 's were' : ' was'} dropped.</div>}
    </div>
  )
}

interface PanelProps {
  coaching: CoachingHandle
}

/** Stage VI coaching: overall summary and priorities. Per-moment tips live in the moment view. */
export default function CoachingPanel({ coaching }: PanelProps) {
  const { state, error, generate } = coaching
  const done = state?.status === 'done' ? state : null
  const facts = useMemo(() => (done ? factIndex(done.coaching) : {}), [done])
  const btn = 'rounded-lg bg-zinc-100 px-3 py-1.5 text-sm font-medium text-zinc-900 disabled:opacity-40'

  return (
    <section className="space-y-3 rounded-xl border border-zinc-800 p-4">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-sm font-medium text-zinc-300">Coaching</h2>
        {done && !done.stale && (
          <button onClick={() => generate(true)} className="ml-auto text-xs text-zinc-500 hover:text-zinc-200">Regenerate</button>
        )}
      </div>

      {(!state || state.status === 'none' || state.status === 'error') && (
        <div className="flex flex-wrap items-center gap-3">
          <button className={btn} disabled={!state} onClick={() => generate(false)}>Get coaching</button>
          <span className="text-xs text-zinc-500">
            Turns the measured numbers (joint angles, limb height, speed, timing) into advice. Only those numbers are
            sent to Claude, never the videos; without Claude access you get rule-based tips.
          </span>
        </div>
      )}
      {state?.status === 'running' && <p className="text-sm text-zinc-400">Writing your coaching…</p>}
      {state?.status === 'error' && <p className="text-sm text-red-400">{state.error}</p>}
      {error && <p className="text-sm text-red-400">{error}</p>}

      {done && (
        <div className="space-y-3">
          {done.stale && (
            <div className="flex flex-wrap items-center gap-3 rounded-lg bg-amber-500/10 px-3 py-2 text-sm text-amber-200">
              The comparison was re-scored since this coaching was written.
              <button className={btn} onClick={() => generate(false)}>Update coaching</button>
            </div>
          )}
          <p className="text-sm text-zinc-100">{done.coaching.summary}</p>
          {done.coaching.priorities.length > 0 && (
            <div className="space-y-2">
              <h3 className="text-xs uppercase tracking-wide text-zinc-500">Work on first</h3>
              <ol className="list-decimal space-y-3 pl-5 marker:text-zinc-500">
                {done.coaching.priorities.map((t, i) => <TipItem key={i} tip={t} facts={facts} />)}
              </ol>
            </div>
          )}
          {done.coaching.moments.length > 0 && (
            <p className="text-xs text-zinc-500">Tips for each flagged moment are in the moment view below.</p>
          )}
          <SourceNote c={done.coaching} />
        </div>
      )}
    </section>
  )
}

/** The coach's tips for one flagged moment (shown inside the moment view). */
export function MomentCoaching({ coaching, moment }: { coaching: CoachingHandle; moment: number }) {
  const done = coaching.state?.status === 'done' ? coaching.state : null
  const facts = useMemo(() => (done ? factIndex(done.coaching) : {}), [done])
  const advice: MomentAdvice | undefined = done?.coaching.moments.find((m) => m.moment === moment)
  if (!advice) return null
  return (
    <div className="space-y-2 rounded-lg bg-violet-500/5 p-3 ring-1 ring-violet-400/20">
      <h3 className="text-xs uppercase tracking-wide text-violet-300">
        Coach{done?.stale ? ' (outdated)' : ''}: {advice.headline}
      </h3>
      <ul className="space-y-2">
        {advice.tips.map((t, i) => <TipItem key={i} tip={t} facts={facts} />)}
      </ul>
    </div>
  )
}
