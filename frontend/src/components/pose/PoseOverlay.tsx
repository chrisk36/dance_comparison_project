import { useEffect, useRef } from 'react'
import type { Poses, Results } from '../../types'
import { compLimbFor, drawSkeleton, errorColor, fitCanvas, jointsAt, limbErrorsAt, mapJoints, NEUTRAL } from './skeleton'

interface Props {
  poses: Poses
  results: Results
  which: 'reference' | 'comparison'
  frame: number
  /** Matches the video's CSS mirroring so the skeleton stays on the dancer. */
  flipped: boolean
}

/**
 * Skeleton drawn over a video (object-contain), limbs coloured by how far they are from the
 * matching reference limb in this frame: green within tolerance, amber partly off, red fully off.
 */
export default function PoseOverlay({ poses, results, which, frame, flipped }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const el = canvas.current
    if (!el) return
    const draw = () => {
      const { ctx, w, h } = fitCanvas(el)
      const track = poses[which]
      const j = jointsAt(poses, track, Math.min(frame, track.points.length - 1))
      if (!j) return
      const s = Math.min(w / track.width, h / track.height)
      const ox = (w - track.width * s) / 2
      const oy = (h - track.height * s) / 2
      const errs = limbErrorsAt(results, frame)
      // Comparison limbs carry the error of the reference limb they were scored against.
      const errOf = (limb: string) => errs[which === 'reference' ? limb : compLimbFor(limb, poses.mirrored)]
      const thetaMax = (results.params.theta_max_deg as number) ?? 45
      // Unscored frames (no full pose in one of the videos) are often partial detections on
      // intros/end cards: show them faintly, without match colours, and never outside the picture.
      const scored = results.frames.score[frame] != null
      ctx.save()
      ctx.beginPath()
      ctx.rect(ox, oy, track.width * s, track.height * s)
      ctx.clip()
      drawSkeleton(ctx, poses, mapJoints(j, ([x, y]) => [ox + x * s, oy + y * s]), {
        limbColor: (limb) => (scored ? errorColor(errOf(limb), results) : NEUTRAL),
        emphasise: (limb) => scored && (errOf(limb) ?? 0) >= thetaMax,
        lineWidth: Math.max(2, Math.min(w, h) / 140),
        jointRadius: Math.max(2, Math.min(w, h) / 170),
        alpha: scored ? 0.9 : 0.3,
      })
      ctx.restore()
    }
    draw()
    const ro = new ResizeObserver(draw)
    ro.observe(el)
    return () => ro.disconnect()
  }, [poses, results, which, frame])

  return (
    <canvas ref={canvas} className="pointer-events-none absolute inset-0 h-full w-full"
      style={flipped ? { transform: 'scaleX(-1)' } : undefined} />
  )
}
