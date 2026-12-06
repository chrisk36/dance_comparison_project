import { useEffect, useRef } from 'react'
import type { Poses, PoseTrack } from '../../types'
import { drawSkeleton, fitCanvas, jointsAt, mapJoints } from './skeleton'

// Dancers who are not part of the selected pairing.
const OTHER_DANCER = '#a1a1aa'

interface Props {
  /** Joint names and limbs (shared by every dancer). */
  poses: Poses
  /** Every tracked dancer of this video, by dancer number. */
  tracks: PoseTrack[]
  /** The dancer in the selected pairing: drawn by the match-coloured PoseOverlay, so skipped here. */
  selected: number
  frame: number
  /** The video is shown mirrored: positions are mapped, so the dancer numbers stay readable. */
  flipped: boolean
}

/** Skeletons of the dancers found in a video who are not in the selected pairing, in grey. */
export default function DancerOverlay({ poses, tracks, selected, frame, flipped }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const el = canvas.current
    if (!el || !tracks.length) return
    const draw = () => {
      const { ctx, w, h } = fitCanvas(el)
      const { width, height } = tracks[0]
      const s = Math.min(w / width, h / height)
      const ox = (w - width * s) / 2
      const oy = (h - height * s) / 2
      const place = ([x, y]: [number, number]): [number, number] => {
        const px = ox + x * s
        return [flipped ? w - px : px, oy + y * s]
      }
      ctx.save()
      ctx.beginPath()
      ctx.rect(ox, oy, width * s, height * s)
      ctx.clip()
      const line = Math.max(2, Math.min(w, h) / 140)
      for (let d = 0; d < tracks.length; d++) {
        if (d === selected) continue
        const track = tracks[d]
        const j = jointsAt(poses, track, Math.min(frame, track.points.length - 1))
        if (!j) continue
        drawSkeleton(ctx, poses, mapJoints(j, place), {
          limbColor: () => OTHER_DANCER,
          lineWidth: line,
          jointRadius: Math.max(2, Math.min(w, h) / 170),
          alpha: 0.6,
        })
      }
      ctx.restore()
    }
    draw()
    const ro = new ResizeObserver(draw)
    ro.observe(el)
    return () => ro.disconnect()
  }, [poses, tracks, selected, frame, flipped])

  return <canvas ref={canvas} className="pointer-events-none absolute inset-0 h-full w-full" />
}
