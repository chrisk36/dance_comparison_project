import type { Dancers } from '../../types'

interface Props {
  dancers: Dancers
  /** Selected reference / comparison dancer (0-based). */
  reference: number
  comparison: number
  /** A pairing is being scored. */
  busy: boolean
  onChange(reference: number, comparison: number): void
}

/** The scored pairings, with their scores: choose whose coaching to see. */
export default function PairChips({ dancers, reference, comparison, busy, onChange }: Props) {
  return (
    <div className="flex flex-wrap gap-1.5">
      {dancers.pairs.map((p) => {
        const on = p.reference === reference && p.comparison === comparison
        return (
          <button key={`${p.reference}-${p.comparison}`} type="button" disabled={busy} aria-pressed={on}
            onClick={() => onChange(p.reference, p.comparison)}
            className={`rounded-full px-2.5 py-0.5 text-xs tabular-nums ring-1 transition-colors disabled:opacity-50 ${
              on ? 'bg-brand text-white ring-brand' : 'bg-white text-slate-600 ring-slate-200 hover:ring-brand'}`}>
            Ref {p.reference + 1} ↔ You {p.comparison + 1}{p.overall_score == null ? '' : ` · ${Math.round(p.overall_score)}`}
          </button>
        )
      })}
    </div>
  )
}
