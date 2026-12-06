import type { Reason } from '../../types'

const KIND_LABEL: Record<Reason['kind'], string> = {
  limbs: 'Limbs',
  timing: 'Timing',
  mirroring: 'Mirroring',
  alignment_confidence: 'Alignment',
  pose_visibility: 'Tracking',
  freestyle: 'Freestyle',
}

const SEVERITY_STYLE: Record<Reason['severity'], { dot: string; text: string; label: string }> = {
  major: { dot: 'bg-red-400', text: 'text-zinc-100', label: 'Main cause' },
  minor: { dot: 'bg-amber-400', text: 'text-zinc-200', label: 'Contributes' },
  info: { dot: 'bg-sky-400', text: 'text-zinc-300', label: 'Not penalised' },
}

/** Measured causes behind a score, most important first. */
export default function ReasonList({ reasons, compact = false }: { reasons: Reason[]; compact?: boolean }) {
  if (reasons.length === 0) return <p className="text-sm text-zinc-500">No explanation available.</p>
  return (
    <ul className="space-y-2">
      {reasons.map((r, i) => {
        const st = SEVERITY_STYLE[r.severity]
        return (
          <li key={i} className="flex gap-3 rounded-lg bg-zinc-900 px-3 py-2">
            <span className={`mt-1.5 h-2 w-2 flex-none rounded-full ${st.dot}`} title={st.label} />
            <div className="min-w-0 space-y-0.5">
              <div className="flex flex-wrap items-baseline gap-x-2">
                <span className={`text-sm font-medium ${st.text}`}>{r.title}</span>
                <span className="text-[11px] uppercase tracking-wide text-zinc-500">
                  {KIND_LABEL[r.kind]} · {st.label}
                </span>
              </div>
              {!compact && <p className="text-sm text-zinc-400">{r.detail}</p>}
            </div>
          </li>
        )
      })}
    </ul>
  )
}
