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

const key = (r: number, c: number) => `${r}-${c}`

/** Match a reference dancer with a comparison dancer; scored pairings show their score. */
export default function DancerPicker({ dancers, reference, comparison, busy, onChange }: Props) {
  const scored = new Map(dancers.pairs.map((p) => [key(p.reference, p.comparison), p.overall_score]))
  const select = 'rounded-md bg-slate-100 px-1.5 py-0.5 text-slate-700 disabled:opacity-50'
  const score = (r: number, c: number) => {
    const v = scored.get(key(r, c))
    return v == null ? '' : ` · ${Math.round(v)}`
  }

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
      <div className="flex flex-wrap gap-1.5">
        {dancers.pairs.map((p) => {
          const on = p.reference === reference && p.comparison === comparison
          return (
            <button key={key(p.reference, p.comparison)} type="button" disabled={busy}
              onClick={() => onChange(p.reference, p.comparison)}
              className={`rounded-full px-2.5 py-0.5 text-xs tabular-nums ring-1 transition-colors disabled:opacity-50 ${
                on ? 'bg-brand text-white ring-brand' : 'bg-white text-slate-600 ring-slate-200 hover:ring-brand'}`}>
              Ref {p.reference + 1} ↔ You {p.comparison + 1}{score(p.reference, p.comparison)}
            </button>
          )
        })}
      </div>
    </div>
  )
}
