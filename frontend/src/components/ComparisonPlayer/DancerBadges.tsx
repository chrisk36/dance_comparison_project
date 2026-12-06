import { useEffect, useRef, useState } from 'react'
import type { VideoDancers } from '../../types'

interface Props {
  dancers: VideoDancers
  /** Picture size of the clip, to place badges where the video is drawn (object-contain). */
  width: number
  height: number
  frame: number
  selected: number
  /** The video is shown mirrored with CSS: put badges where the dancers appear. */
  flipped: boolean
  onPick(id: number): void
}

/** Numbered badges on the dancers of a video: click one to match that dancer. */
export default function DancerBadges({ dancers, width, height, frame, selected, flipped, onPick }: Props) {
  const box = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ w: 0, h: 0 })

  useEffect(() => {
    const el = box.current
    if (!el) return
    const measure = () => setSize({ w: el.clientWidth, h: el.clientHeight })
    measure()
    const ro = new ResizeObserver(measure)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const s = Math.min(size.w / width, size.h / height)
  const ox = (size.w - width * s) / 2
  const oy = (size.h - height * s) / 2

  return (
    <div ref={box} className="pointer-events-none absolute inset-0">
      {dancers.dancers.map((d) => {
        // Where the dancer was last seen: the badge stays put through short drop-outs.
        let c: [number, number] | null = null
        for (let f = Math.min(frame, d.centre.length - 1); f >= 0 && f > frame - 45; f--) {
          if (d.centre[f]) { c = d.centre[f]; break }
        }
        if (!c || !size.w) return null
        const x = ox + (flipped ? 1 - c[0] : c[0]) * width * s
        const y = oy + c[1] * height * s
        const on = d.id === selected
        return (
          <button key={d.id} type="button" onClick={() => onPick(d.id)} title={`${d.label}${on ? ' (selected)' : ': click to match this dancer'}`}
            className={`pointer-events-auto absolute grid size-7 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full text-xs font-bold shadow-md ring-2 transition-colors ${
              on ? 'bg-brand text-white ring-white' : 'bg-white/85 text-slate-600 ring-slate-300 hover:bg-white'}`}
            style={{ left: x, top: y }}>
            {d.id + 1}
          </button>
        )
      })}
    </div>
  )
}
