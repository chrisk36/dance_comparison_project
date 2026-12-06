import { useEffect, useRef, useState } from 'react'

export interface Point {
  x: number
  y: number
}

interface Props {
  /** Picture size of the clip, to map clicks to picture positions (the video is object-contain). */
  width: number
  height: number
  /** Clicked dancers so far, in order, as 0..1 picture positions. */
  points: Point[]
  /** The video is shown mirrored with CSS: clicks and markers are mapped back. */
  flipped: boolean
  max: number
  onAdd(p: Point): void
}

/** Covers a video while picking dancers: each click on a person adds the next numbered marker. */
export default function SeedLayer({ width, height, points, flipped, max, onAdd }: Props) {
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

  function click(e: React.MouseEvent) {
    if (points.length >= max) return
    const r = e.currentTarget.getBoundingClientRect()
    const nx = (e.clientX - r.left - ox) / (width * s)
    const ny = (e.clientY - r.top - oy) / (height * s)
    if (nx < 0 || nx > 1 || ny < 0 || ny > 1) return // clicked the letterbox, not the picture
    onAdd({ x: flipped ? 1 - nx : nx, y: ny })
  }

  return (
    <div ref={box} onClick={click} role="presentation"
      className={`absolute inset-0 bg-brand/10 ${points.length < max ? 'cursor-crosshair' : 'cursor-default'}`}>
      {points.map((p, i) => (
        <span key={i} className="pointer-events-none absolute grid size-7 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full bg-brand text-xs font-bold text-white shadow-md ring-2 ring-white"
          style={{ left: ox + (flipped ? 1 - p.x : p.x) * width * s, top: oy + p.y * height * s }}>
          {i + 1}
        </span>
      ))}
    </div>
  )
}
