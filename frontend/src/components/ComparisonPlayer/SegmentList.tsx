import type { Segment } from '../../types'
import { formatPart, formatTime } from '../../format'

interface Props {
  segments: Segment[]
  activeIndex: number
  selectedIndex: number | null
  onSelect(s: Segment): void
}

const SEVERITY_STYLE: Record<Segment['severity_label'], string> = {
  low: 'bg-amber-500/15 text-amber-700',
  medium: 'bg-orange-500/15 text-orange-700',
  high: 'bg-red-500/15 text-red-700',
}

/** The things to fix in a moment (caveats and "not penalised" notes left out). */
function problems(s: Segment) {
  return (s.reasons ?? []).filter((r) => r.severity !== 'info' && r.kind !== 'pose_visibility')
}

export default function SegmentList({ segments, activeIndex, selectedIndex, onSelect }: Props) {
  if (segments.length === 0) {
    return <p className="text-sm text-slate-500">No out-of-sync moments found.</p>
  }
  return (
    <ul className="space-y-1.5">
      {segments.map((s, i) => (
        <li key={s.start}>
          <button
            onClick={() => onSelect(s)}
            className={`w-full space-y-0.5 rounded-lg px-3 py-2 text-left text-sm ring-1 transition-colors ${
              i === activeIndex ? 'bg-slate-200' : 'bg-white hover:bg-slate-100'
            } ${i === selectedIndex ? 'ring-slate-400' : 'ring-transparent'}`}
          >
            <div className="flex items-center gap-2">
              <span className="font-medium tabular-nums">
                {formatTime(s.start)}–{formatTime(s.end)}
              </span>
              <span className={`rounded px-1.5 py-0.5 text-xs ${SEVERITY_STYLE[s.severity_label]}`}>
                {s.severity_label}
              </span>
            </div>
            {/* Every problem in the moment, else the worst body parts (older results). */}
            <div className="flex flex-wrap gap-1 pt-0.5">
              {problems(s).length
                ? problems(s).map((r) => (
                  <span key={r.title} className={`rounded px-1.5 py-0.5 text-[11px] ${
                    r.severity === 'major' ? 'bg-red-50 text-red-700' : 'bg-amber-50 text-amber-700'}`}>
                    {r.title}
                  </span>
                ))
                : <span className="text-xs text-slate-500">{s.worst_body_parts.map(formatPart).join(', ')}</span>}
            </div>
          </button>
        </li>
      ))}
    </ul>
  )
}
