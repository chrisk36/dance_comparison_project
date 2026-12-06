import { useState } from 'react'
import { ChevronDown } from 'lucide-react'
import type { Reason } from '../../types'
import { actionable } from './reasons'

const DOT: Record<Reason['severity'], string> = {
  major: 'bg-red-400',
  minor: 'bg-amber-400',
  info: 'bg-slate-300',
}

const SEVERITY_LABEL: Record<Reason['severity'], string> = {
  major: 'Fix this',
  minor: 'Smaller issue',
  info: 'Not penalised',
}

/**
 * Measured problems, most important first: one line each, details on click.
 * Notes that cost no points are hidden behind a toggle.
 */
export default function ReasonList({ reasons, empty = 'Nothing to fix here.' }: { reasons: Reason[]; empty?: string }) {
  const [showInfo, setShowInfo] = useState(false)
  const main = actionable(reasons)
  const info = reasons.filter((r) => r.severity === 'info')
  const shown = showInfo ? [...main, ...info] : main
  return (
    <div className="space-y-1.5">
      {shown.length === 0 && <p className="text-sm text-slate-400">{empty}</p>}
      <ul className="space-y-1">
        {shown.map((r, i) => <ReasonItem key={i} reason={r} />)}
      </ul>
      {info.length > 0 && (
        <button onClick={() => setShowInfo((s) => !s)} className="text-xs text-slate-400 hover:text-ink">
          {showInfo ? 'Hide notes' : `+ ${info.length} note${info.length > 1 ? 's' : ''} that cost no points`}
        </button>
      )}
    </div>
  )
}

function ReasonItem({ reason: r }: { reason: Reason }) {
  const [open, setOpen] = useState(false)
  return (
    <li className="rounded-lg bg-white">
      <button onClick={() => setOpen((o) => !o)} aria-expanded={open} title={SEVERITY_LABEL[r.severity]}
        className="flex w-full items-center gap-2.5 px-3 py-1.5 text-left">
        <span className={`size-2 flex-none rounded-full ${DOT[r.severity]}`} />
        <span className={`flex-1 text-sm ${r.severity === 'info' ? 'text-slate-500' : 'text-ink'}`}>{r.title}</span>
        <ChevronDown size={14} className={`flex-none text-slate-300 transition-transform ${open ? 'rotate-180' : ''}`} />
      </button>
      {open && <p className="px-3 pb-2 pl-[1.85rem] text-xs leading-relaxed text-slate-500">{r.detail}</p>}
    </li>
  )
}
