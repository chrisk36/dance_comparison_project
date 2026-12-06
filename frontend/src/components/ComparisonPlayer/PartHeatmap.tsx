import { useEffect, useMemo, useRef } from 'react'
import { formatPartFor } from '../../format'
import { scoreToColor } from '../../syncColor'
import type { BodyPart, Results } from '../../types'
import { fitCanvas } from '../pose/skeleton'

const PARTS: BodyPart[] = ['left_arm', 'right_arm', 'left_leg', 'right_leg', 'torso', 'head']

interface Props {
  results: Results
  duration: number
  time: number
  selected: { start: number; end: number } | null
  onSeek(t: number): void
}

function smooth(x: (number | null)[], win: number): (number | null)[] {
  const half = Math.floor(win / 2)
  return x.map((v, i) => {
    if (v === null) return null
    let s = 0
    let n = 0
    for (let j = Math.max(0, i - half); j <= Math.min(x.length - 1, i + half); j++) {
      const y = x[j]
      if (y !== null) {
        s += y
        n++
      }
    }
    return s / n
  })
}

/** One row per body part, coloured by how well it matched over time; shows *what* went wrong *when*. */
export default function PartHeatmap({ results, duration, time, selected, onSeek }: Props) {
  const fps = results.fps
  const total = duration || results.frames.t.length / fps
  const threshold = results.params.flag_threshold
  const rows = useMemo(() => {
    const win = Math.max(1, Math.round(((results.params.smooth_s as number) ?? 0.2) * fps))
    return PARTS.map((p) => smooth(results.frames.part_scores[p] ?? [], win))
  }, [results, fps])
  const canvases = useRef<(HTMLCanvasElement | null)[]>([])

  useEffect(() => {
    const draw = () => {
      rows.forEach((row, r) => {
        const el = canvases.current[r]
        if (!el) return
        const { ctx, w, h } = fitCanvas(el)
        const fw = w / (total * fps)
        row.forEach((v, i) => {
          ctx.fillStyle = scoreToColor(v, threshold)
          ctx.globalAlpha = v === null ? 0.35 : 1
          ctx.fillRect(i * fw, 0, fw + 0.5, h)
        })
      })
    }
    draw()
    const ro = new ResizeObserver(draw)
    canvases.current.forEach((c) => c && ro.observe(c))
    return () => ro.disconnect()
  }, [rows, total, fps, threshold])

  const pct = (t: number) => `${(100 * t) / total}%`

  function click(e: React.MouseEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect()
    onSeek(((e.clientX - rect.left) / rect.width) * total)
  }

  return (
    <div className={`grid ${results.mirrored.global ? 'grid-cols-[9.5rem_1fr]' : 'grid-cols-[5.5rem_1fr]'} items-center gap-x-2 gap-y-[3px]`}>
      {PARTS.map((p, r) => (
        <div key={p} className="contents">
          <span className="inline-block text-right text-xs text-zinc-500 first-letter:uppercase">{formatPartFor(p, results.mirrored.global)}</span>
          <div className="relative h-3 cursor-pointer overflow-hidden rounded-sm" onClick={click}>
            <canvas ref={(el) => { canvases.current[r] = el }} className="absolute inset-0 h-full w-full" />
            {(results.freestyle_segments ?? []).filter((f) => f.excluded).map((f) => (
              <div key={f.start} className="pointer-events-none absolute inset-y-0 bg-violet-400/60"
                style={{ left: pct(f.start), width: pct(f.end - f.start) }} />
            ))}
            {selected && (
              <div className="pointer-events-none absolute inset-y-0 border-x-2 border-white/80 bg-white/10"
                style={{ left: pct(selected.start), width: pct(selected.end - selected.start) }} />
            )}
            <div className="pointer-events-none absolute inset-y-0 w-0.5 bg-white" style={{ left: pct(time) }} />
          </div>
        </div>
      ))}
    </div>
  )
}
