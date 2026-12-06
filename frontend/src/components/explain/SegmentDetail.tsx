import { useEffect, useRef, useState, type ReactNode } from 'react'
import { formatTime } from '../../format'
import type { Poses, Results, Segment } from '../../types'
import {
  compLimbFor, drawSkeleton, errorColor, fitCanvas, jointsAt, limbErrorsAt, mapJoints, matchedCompFrame,
  normalise, NEUTRAL, type Joints,
} from '../pose/skeleton'
import ReasonList from './ReasonList'
import { actionable } from './reasons'

interface Props {
  results: Results
  poses: Poses | null
  segment: Segment
  index: number
  onPrev?(): void
  onNext?(): void
  onSeek(t: number): void
  /** The coach's tips for this moment, if coaching was generated. */
  coach?: ReactNode
}

// Body-relative view box (torso length = 1, hips at 0, y down). Fits raised arms and full legs.
const VIEW = { x0: -1.9, x1: 1.9, y0: -2.5, y1: 2.3 }

function limbName(limb: string, mirrored: boolean): string {
  const side = limb.startsWith('l_') ? 'Left ' : limb.startsWith('r_') ? 'Right ' : ''
  const rest = (side ? limb.slice(2) : limb).replace('_', ' ')
  const label = side + (side ? rest : rest.charAt(0).toUpperCase() + rest.slice(1))
  if (!mirrored || !side) return label
  return `${label} (your ${side === 'Left ' ? 'right' : 'left'})`
}

/**
 * Per-segment comparison: side-by-side poses at the matched frames, mismatched limbs highlighted.
 * Render with key={segment index} so the scrubber restarts when the segment changes.
 */
export default function SegmentDetail({ results, poses, segment, index, onPrev, onNext, onSeek, coach }: Props) {
  const fps = results.fps
  const i0 = Math.round(segment.start * fps)
  const i1 = Math.max(i0 + 1, Math.min(results.frames.t.length, Math.round(segment.end * fps)))
  const [frame, setFrame] = useState(i0)
  const [playing, setPlaying] = useState(false)
  const [slow, setSlow] = useState(true)

  // Loop the segment's poses (independent of the videos).
  useEffect(() => {
    if (!playing) return
    let raf = 0
    let last = performance.now()
    let acc = 0
    const tick = (now: number) => {
      acc += ((now - last) / 1000) * fps * (slow ? 0.5 : 1)
      last = now
      if (acc >= 1) {
        const step = Math.floor(acc)
        acc -= step
        setFrame((f) => (f + step >= i1 ? i0 : f + step))
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, slow, fps, i0, i1])

  const compFrame = matchedCompFrame(results, frame)
  const lag = results.frames.lag_frames[frame]
  const frameScore = results.frames.score[frame]
  const theta = { free: results.params.theta_free_deg, max: results.params.theta_max_deg }
  const mirrored = results.mirrored.global
  const limbErrors = segment.limb_errors ?? []
  const fixes = actionable(segment.reasons ?? []).filter((r) => r.kind !== 'pose_visibility').length

  return (
    <section className="space-y-4 rounded-xl border border-line p-4">
      <header className="flex flex-wrap items-center gap-3">
        <h2 className="text-sm font-medium text-ink">
          Moment {index + 1}: {formatTime(segment.start)}–{formatTime(segment.end)}
        </h2>
        <span className="text-xs text-slate-400">
          {segment.severity_label} · score {Math.round(segment.mean_score)}
        </span>
        <div className="ml-auto flex gap-1">
          <button disabled={!onPrev} onClick={onPrev}
            className="rounded-md bg-slate-100 px-2.5 py-1 text-xs disabled:opacity-30">← Prev</button>
          <button disabled={!onNext} onClick={onNext}
            className="rounded-md bg-slate-100 px-2.5 py-1 text-xs disabled:opacity-30">Next →</button>
        </div>
      </header>

      <div className="grid gap-5 @2xl:grid-cols-[3fr_2fr]">
        <div className="space-y-3">
          {poses ? (
            <>
              <div className="grid grid-cols-3 gap-2">
                <PoseFigure title="Reference" poses={poses} results={results} refFrame={frame} compFrame={compFrame} mode="reference" />
                <PoseFigure title={mirrored ? 'You (mirrored)' : 'You'} poses={poses} results={results} refFrame={frame} compFrame={compFrame} mode="comparison" />
                <PoseFigure title="Overlay" poses={poses} results={results} refFrame={frame} compFrame={compFrame} mode="overlay" />
              </div>
              <div className="flex flex-wrap items-center gap-3">
                <button onClick={() => setPlaying((p) => !p)}
                  className="w-20 rounded-md bg-brand px-3 py-1 text-sm font-medium text-white">
                  {playing ? 'Pause' : 'Play'}
                </button>
                <label className="flex items-center gap-1.5 text-xs text-slate-500">
                  <input type="checkbox" checked={slow} onChange={(e) => setSlow(e.target.checked)} /> 0.5×
                </label>
                <input type="range" min={i0} max={i1 - 1} value={frame} className="flex-1 accent-brand"
                  onChange={(e) => {
                    const f = Number(e.target.value)
                    setPlaying(false)
                    setFrame(f)
                    onSeek(f / fps)
                  }} />
                <span className="w-44 text-right text-xs tabular-nums text-slate-500">
                  {formatTime(frame / fps)} · score {frameScore === null ? '—' : Math.round(frameScore)}
                </span>
              </div>
              <p className="text-xs text-slate-400"
                title={(lag ? `Your pose is shown ${Math.abs(lag / fps).toFixed(2)} s ${lag > 0 ? 'later' : 'earlier'}: the timing shift the score tolerated here. ` : '')
                  + 'Figures are hip-centred and scaled to torso length, as scored.'}>
                <span className="inline-flex items-center gap-2">
                  <Swatch color={errorColor(0, results)} /> within {theta.free}°
                  <Swatch color={errorColor(theta.free + 1, results)} /> partly off
                  <Swatch color={errorColor(theta.max, results)} /> ≥ {theta.max}° off
                </span>
              </p>
            </>
          ) : (
            <p className="rounded-lg bg-white p-3 text-sm text-slate-400">
              Pose views need poses.json, which this job doesn't have. Run the comparison again to see them.
            </p>
          )}
        </div>

        <div className="space-y-4">
          {coach}
          <div className="space-y-2">
            <h3 className="text-xs uppercase tracking-wide text-slate-400">
              What to fix{fixes > 1 ? ` · ${fixes} problems` : ''}
            </h3>
            <ReasonList reasons={segment.reasons ?? []} />
          </div>
          {limbErrors.length > 0 && (
            <div className="space-y-1.5">
              <h3 className="text-xs uppercase tracking-wide text-slate-400">Limb angle error over this moment</h3>
              <table className="w-full text-sm">
                <tbody>
                  {limbErrors.slice(0, 6).map((le) => (
                    <tr key={le.limb} className={le.mean_err_deg >= theta.max ? 'text-ink' : 'text-slate-500'}>
                      <td className="py-0.5 pr-2">{limbName(le.limb, mirrored)}</td>
                      <td className="w-24 py-0.5">
                        <div className="h-1.5 overflow-hidden rounded-full bg-slate-100">
                          <div className="h-full rounded-full" style={{
                            width: `${Math.min(100, (100 * le.mean_err_deg) / 120)}%`,
                            backgroundColor: errorColor(le.mean_err_deg, results),
                          }} />
                        </div>
                      </td>
                      <td className="py-0.5 pl-2 text-right tabular-nums">{Math.round(le.mean_err_deg)}°</td>
                      <td className="py-0.5 pl-3 text-xs text-slate-400">
                        {le.ref_direction && le.comp_direction && le.ref_direction !== le.comp_direction
                          ? `${le.ref_direction} → ${le.comp_direction}` : ''}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="text-xs text-slate-400">Directions are as seen on screen: reference → yours.</p>
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

function Swatch({ color }: { color: string }) {
  return <span className="inline-block h-2 w-3 rounded-sm" style={{ backgroundColor: color }} />
}

interface FigureProps {
  title: string
  poses: Poses
  results: Results
  refFrame: number
  compFrame: number
  mode: 'reference' | 'comparison' | 'overlay'
}

function PoseFigure({ title, poses, results, refFrame, compFrame, mode }: FigureProps) {
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const el = canvas.current
    if (!el) return
    const draw = () => {
      const { ctx, w, h } = fitCanvas(el)
      const s = Math.min(w / (VIEW.x1 - VIEW.x0), h / (VIEW.y1 - VIEW.y0))
      const ox = (w - (VIEW.x1 - VIEW.x0) * s) / 2 - VIEW.x0 * s
      const oy = (h - (VIEW.y1 - VIEW.y0) * s) / 2 - VIEW.y0 * s
      const toCanvas = (j: Joints) => mapJoints(j, ([x, y]) => [ox + x * s, oy + y * s])
      const errs = limbErrorsAt(results, refFrame)
      const thetaMax = results.params.theta_max_deg
      const lw = Math.max(2.5, s * 0.09)
      const jr = Math.max(2, s * 0.05)
      const refRaw = jointsAt(poses, poses.reference, refFrame)
      const compRaw = jointsAt(poses, poses.comparison, compFrame)
      const ref = refRaw && normalise(refRaw)
      const comp = compRaw && normalise(compRaw, poses.mirrored)
      const compErr = (limb: string) => errs[compLimbFor(limb, poses.mirrored)]

      if (mode === 'reference' && ref) {
        drawSkeleton(ctx, poses, toCanvas(ref), {
          limbColor: (l) => errorColor(errs[l], results), emphasise: (l) => (errs[l] ?? 0) >= thetaMax,
          lineWidth: lw, jointRadius: jr,
        })
      }
      if (mode === 'comparison' && comp) {
        drawSkeleton(ctx, poses, toCanvas(comp), {
          limbColor: (l) => errorColor(compErr(l), results), emphasise: (l) => (compErr(l) ?? 0) >= thetaMax,
          lineWidth: lw, jointRadius: jr,
        })
      }
      if (mode === 'overlay') {
        if (ref) drawSkeleton(ctx, poses, toCanvas(ref), { limbColor: () => NEUTRAL, lineWidth: lw * 1.6, jointRadius: 0, alpha: 0.28 })
        if (comp) {
          drawSkeleton(ctx, poses, toCanvas(comp), {
            limbColor: (l) => errorColor(compErr(l), results), emphasise: (l) => (compErr(l) ?? 0) >= thetaMax,
            lineWidth: lw * 0.8, jointRadius: jr * 0.8,
          })
        }
      }
      if ((mode !== 'comparison' && !ref) || (mode !== 'reference' && !comp)) {
        ctx.fillStyle = '#71717a'
        ctx.font = '12px system-ui'
        ctx.textAlign = 'center'
        ctx.fillText('no pose in this frame', w / 2, 16)
      }
    }
    draw()
    const ro = new ResizeObserver(draw)
    ro.observe(el)
    return () => ro.disconnect()
  }, [poses, results, refFrame, compFrame, mode])

  return (
    <figure className="space-y-1">
      <canvas ref={canvas} className="aspect-[4/5] w-full rounded-lg bg-stage" />
      <figcaption className="text-center text-xs text-slate-500">
        {title}
        {mode === 'overlay' && <span className="text-slate-400"> · reference in grey</span>}
      </figcaption>
    </figure>
  )
}
