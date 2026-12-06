import { RATING_LABEL, RATING_STYLE, verdict } from '../../calibration'
import { formatPartFor } from '../../format'
import { scoreToColor } from '../../syncColor'
import type { Calibration, Results } from '../../types'
import ReasonList from './ReasonList'

interface Props {
  results: Results
  calibration: Calibration | null
}

/** "Why this score": calibrated verdict, measured causes, and the per-body-part breakdown. */
export default function ScoreExplanation({ results, calibration }: Props) {
  const ex = results.explanation
  const score = results.overall_score
  const label = score !== null && calibration ? verdict(score, calibration) : null

  return (
    <section className="space-y-4 rounded-xl border border-line p-4">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-sm font-medium text-slate-600">Why this score</h2>
        {label && calibration && (
          <span className={`rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ${RATING_STYLE[label]}`}
            title={calibration.guidelines[label]}>
            Verdict: {RATING_LABEL[label]}
          </span>
        )}
      </div>

      {!ex ? (
        <p className="text-sm text-slate-400">
          This comparison was scored before explanations were added. Run it again to see why it got this score.
        </p>
      ) : (
        <div className="grid gap-5 @2xl:grid-cols-[3fr_2fr]">
          <div className="space-y-3">
            <p className="text-sm text-ink">{ex.summary}</p>
            <ReasonList reasons={ex.reasons} />
          </div>
          <div className="space-y-2">
            <h3 className="text-xs uppercase tracking-wide text-slate-400">Match by body part</h3>
            <ul className="space-y-2">
              {[...ex.parts].sort((a, b) => b.weight_share - a.weight_share).map((p) => (
                <li key={p.part} className="space-y-1">
                  <div className="flex justify-between text-sm">
                    <span className="inline-block text-slate-600 first-letter:uppercase">{formatPartFor(p.part, results.mirrored.global)}</span>
                    <span className="tabular-nums text-slate-500">
                      {p.mean_score === null ? '—' : Math.round(p.mean_score)}
                      <span className="ml-2 text-xs text-slate-400">{Math.round(p.weight_share * 100)}% of score</span>
                    </span>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-slate-100">
                    <div className="h-full rounded-full" style={{
                      width: `${p.mean_score ?? 0}%`,
                      backgroundColor: scoreToColor(p.mean_score, results.params),
                    }} />
                  </div>
                </li>
              ))}
            </ul>
            <dl className="grid grid-cols-2 gap-x-3 gap-y-1 pt-2 text-xs text-slate-400">
              <dt>Frames flagged</dt>
              <dd className="text-right tabular-nums text-slate-600">
                {ex.pct_frames_flagged === null ? '—' : `${Math.round(ex.pct_frames_flagged)}%`}
              </dd>
              <dt>Pose tracked</dt>
              <dd className="text-right tabular-nums text-slate-600">{Math.round(ex.pose_coverage * 100)}%</dd>
              <dt>Typical lag</dt>
              <dd className="text-right tabular-nums text-slate-600">
                {ex.median_lag_s === null ? '—' : `${ex.median_lag_s > 0 ? '+' : ''}${ex.median_lag_s.toFixed(2)} s`}
              </dd>
              <dt>Audio alignment</dt>
              <dd className="text-right tabular-nums text-slate-600">
                {Math.round(results.alignment.alignment_confidence * 100)}% confident
              </dd>
            </dl>
          </div>
        </div>
      )}
    </section>
  )
}
