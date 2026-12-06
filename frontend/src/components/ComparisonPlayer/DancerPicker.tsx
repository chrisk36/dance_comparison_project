import { Loader2 } from 'lucide-react'
import type { Dancers } from '../../types'

interface Props {
  dancers: Dancers
  /** Selected reference / comparison dancer (0-based). */
  reference: number
  comparison: number
  /** A new pairing is being scored. */
  busy: boolean
  onChange(reference: number, comparison: number): void
}

/** Match a reference dancer with a comparison dancer (the scored pairings are listed in the Coach tab). */
export default function DancerPicker({ dancers, reference, comparison, busy, onChange }: Props) {
  const select = 'rounded-md bg-slate-100 px-1.5 py-0.5 text-slate-700 disabled:opacity-50'

  return (
    <div className="space-y-2 rounded-xl border border-line px-3 py-2.5">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2 text-xs text-slate-500">
        <span className="font-medium text-ink">Match dancers</span>
        <label className="flex items-center gap-1.5">
          Reference
          <select className={select} value={reference} disabled={busy}
            onChange={(e) => onChange(Number(e.target.value), comparison)}>
            {dancers.reference.dancers.map((d) => <option key={d.id} value={d.id}>{d.label}</option>)}
          </select>
        </label>
        <span aria-hidden>↔</span>
        <label className="flex items-center gap-1.5">
          You
          <select className={select} value={comparison} disabled={busy}
            onChange={(e) => onChange(reference, Number(e.target.value))}>
            {dancers.comparison.dancers.map((d) => <option key={d.id} value={d.id}>{d.label}</option>)}
          </select>
        </label>
        {busy && <span className="flex items-center gap-1 text-brand"><Loader2 size={12} className="animate-spin" />Scoring this pairing…</span>}
        <span className="ml-auto text-slate-400">Or click a numbered dancer in a video</span>
      </div>
    </div>
  )
}
