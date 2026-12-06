import { useEffect, useRef, useState } from 'react'
import type { JobState, JobStatus } from '../types'

interface Step {
  state: JobState
  title: string
  detail: string
}

const STEPS: Step[] = [
  { state: 'queued', title: 'Preparing', detail: 'Uploading your videos and waiting for a free slot' },
  { state: 'downloading', title: 'Downloading', detail: 'Fetching the TikTok videos' },
  { state: 'aligning', title: 'Matching the music', detail: 'Finding where the two soundtracks line up' },
  { state: 'pose', title: 'Tracking the dancers', detail: 'Following every joint, frame by frame' },
  { state: 'scoring', title: 'Scoring', detail: 'Comparing the moves and finding what to fix' },
]

/** How far the bar may drift past the last reported value while waiting for the next one. */
const CREEP = 0.025

function duration(s: number): string {
  const r = Math.max(1, Math.round(s))
  return r < 60 ? `${r}s` : `${Math.floor(r / 60)}m ${String(r % 60).padStart(2, '0')}s`
}

/**
 * The bar eases toward the reported progress (quickly when behind, then creeps slowly so it never
 * looks frozen between updates) and never goes backwards.
 */
function useSmoothProgress(target: number): number {
  const [shown, setShown] = useState(target)
  const targetRef = useRef(target)
  useEffect(() => {
    targetRef.current = target
  }, [target])
  useEffect(() => {
    let raf = 0
    let last = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000)
      last = now
      setShown((v) => {
        const t = targetRef.current
        if (t >= 1) return 1
        const cap = Math.min(0.99, t + CREEP)
        // behind: close ~95% of the gap per second; caught up: drift toward the cap, slowing as it nears it
        const next = v < t ? v + (t - v) * (1 - Math.exp(-3 * dt)) + 0.002 * dt : v + (cap - v) * (1 - Math.exp(-0.1 * dt))
        return Math.max(v, Math.min(cap, next))
      })
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [])
  return shown
}

/** Seconds left, from the rate of progress since tracking began; null until that rate is reliable. */
function useEta(progress: number, state: JobState, now: number): number | null {
  const [a, setAnchor] = useState<{ t: number; p: number } | null>(null)
  if (state === 'pose' && !a) setAnchor({ t: now, p: progress })
  if (!a || state === 'done') return null
  const elapsed = (now - a.t) / 1000
  const gained = progress - a.p
  if (elapsed < 3 || gained < 0.08) return null
  return ((1 - progress) * elapsed) / gained
}

/** Progress while a job runs: a smooth bar, the current step in words, time left, and step timings. */
export default function LoadingScreen({ status }: { status: JobStatus | null }) {
  const [started] = useState(() => Date.now())
  const [now, setNow] = useState(() => Date.now())
  // When each step started; a step's duration is the gap to the next one.
  const [entered, setEntered] = useState<Partial<Record<JobState, number>>>({})
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 500)
    return () => window.clearInterval(id)
  }, [])

  const state = status?.status ?? 'queued'
  if (!(state in entered)) setEntered((e) => ({ ...e, [state]: Date.now() }))

  // The download step only appears for jobs that have one.
  const steps = STEPS.filter((s) => s.state !== 'downloading' || 'downloading' in entered)
  const current = Math.max(0, steps.findIndex((s) => s.state === state))
  const reported = Math.min(1, status?.progress ?? 0)
  const shown = useSmoothProgress(reported)
  const pct = Math.max(1, Math.floor(shown * 100))
  const eta = useEta(reported, state, now)

  function took(i: number): string | null {
    const from = entered[steps[i].state]
    const to = steps.slice(i + 1).map((s) => entered[s.state]).find((t) => t !== undefined)
    return from !== undefined && to !== undefined ? duration((to - from) / 1000) : null
  }

  return (
    <div className="mx-auto max-w-lg pt-20">
      <div className="relative overflow-hidden rounded-[14px] border border-line bg-white p-8 shadow-[0_12px_40px_-12px_#7250d333]">
        {/* soft glow behind the card */}
        <div className="pointer-events-none absolute -top-24 left-1/2 h-48 w-80 -translate-x-1/2 rounded-full bg-brand/10 blur-3xl" />

        <div className="relative flex items-end justify-between gap-4">
          <div className="min-w-0">
            <div className="text-[10px] font-bold uppercase tracking-[2px] text-[#7864c8]">Analysing</div>
            <h2 className="mt-2 font-display text-2xl font-extrabold tracking-[-0.5px] text-ink">{steps[current].title}</h2>
            {/* key: fade in each new detail line */}
            <p key={status?.detail ?? state} className="mt-1 animate-[fadein_0.4s_ease-out] text-sm text-slate-500">
              {status?.detail ?? steps[current].detail}
            </p>
          </div>
          <div className="shrink-0 text-right">
            <div className="font-display text-3xl font-extrabold tabular-nums text-ink">{pct}<span className="text-lg text-slate-400">%</span></div>
            <div className="text-xs tabular-nums text-slate-400">
              {eta !== null ? `about ${duration(Math.ceil(eta / 5) * 5)} left` : duration((now - started) / 1000)}
            </div>
          </div>
        </div>

        <div className="relative mt-6 h-2.5 overflow-hidden rounded-full bg-slate-100" role="progressbar"
          aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
          <div className="relative h-full overflow-hidden rounded-full bg-gradient-to-r from-[#b1a2f3] to-brand"
            style={{ width: `${shown * 100}%` }}>
            <div className="absolute inset-0 animate-[shimmer_1.6s_linear_infinite] bg-gradient-to-r from-transparent via-white/50 to-transparent" />
          </div>
        </div>

        <ol className="relative mt-7 space-y-3">
          {steps.map((s, i) => {
            const done = i < current
            const active = i === current
            const time = done ? took(i) : null
            return (
              <li key={s.state} className="flex items-center gap-3 text-sm">
                <span className={`grid size-6 shrink-0 place-items-center rounded-full text-[11px] font-semibold transition-colors ${
                  done ? 'bg-brand text-white'
                    : active ? 'bg-brand/15 text-brand ring-2 ring-brand/70'
                      : 'bg-slate-100 text-slate-400'}`}>
                  {done ? '✓' : active ? <span className="size-2 animate-pulse rounded-full bg-brand" /> : i + 1}
                </span>
                <span className={done ? 'text-slate-500' : active ? 'font-medium text-ink' : 'text-slate-400'}>
                  {s.title}
                </span>
                {time && <span className="ml-auto text-xs tabular-nums text-slate-400">{time}</span>}
              </li>
            )
          })}
        </ol>
      </div>
      <p className="mt-4 text-center text-xs text-slate-400">
        Tracking takes the longest. You can leave this tab open; the link in the address bar reopens the results.
      </p>
    </div>
  )
}
