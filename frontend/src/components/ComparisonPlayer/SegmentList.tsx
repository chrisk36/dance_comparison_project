import type { Segment } from '../../types'
import { formatPart, formatTime } from '../../format'

interface Props {
  segments: Segment[]
  activeIndex: number
  selectedIndex: number | null
  onSelect(s: Segment): void
}

const SEVERITY_STYLE: Record<Segment['severity_label'], string> = {
  low: 'bg-amber-500/15 text-amber-300',
  medium: 'bg-orange-500/15 text-orange-300',
  high: 'bg-red-500/15 text-red-300',
}

export default function SegmentList({ segments, activeIndex, selectedIndex, onSelect }: Props) {
  if (segments.length === 0) {
    return <p className="text-sm text-zinc-400">No out-of-sync moments found.</p>
  }
  return (
    <ul className="space-y-1.5">
      {segments.map((s, i) => (
        <li key={s.start}>
          <button
            onClick={() => onSelect(s)}
            className={`w-full space-y-0.5 rounded-lg px-3 py-2 text-left text-sm ring-1 transition-colors ${
              i === activeIndex ? 'bg-zinc-700' : 'bg-zinc-900 hover:bg-zinc-800'
            } ${i === selectedIndex ? 'ring-zinc-400' : 'ring-transparent'}`}
          >
            <div className="flex items-center gap-2">
              <span className="font-medium tabular-nums">
                {formatTime(s.start)}–{formatTime(s.end)}
              </span>
              <span className={`rounded px-1.5 py-0.5 text-xs ${SEVERITY_STYLE[s.severity_label]}`}>
                {s.severity_label}
              </span>
            </div>
            {/* Main cause if explained, else the worst body parts. */}
            <div className="truncate text-xs text-zinc-400">
              {s.reasons?.[0]?.title ?? s.worst_body_parts.map(formatPart).join(', ')}
            </div>
          </button>
        </li>
      ))}
    </ul>
  )
}
