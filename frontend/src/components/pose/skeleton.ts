// Skeleton geometry and limb colouring shared by the video overlays and the segment pose views.
import type { Poses, PoseTrack, Results } from '../../types'

export type Pt = [number, number]
export type Joints = Record<string, Pt | null>

/** Joint positions (pixels) of one frame, including the virtual mid_hip / mid_shoulder joints. */
export function jointsAt(poses: Poses, track: PoseTrack, frame: number): Joints | null {
  const flat = track.points[frame]
  if (!flat) return null
  const out: Joints = {}
  poses.joints.forEach((name, j) => {
    const x = flat[2 * j]
    const y = flat[2 * j + 1]
    out[name] = x === null || y === null ? null : [x, y]
  })
  out.mid_hip = mid(out.l_hip, out.r_hip)
  out.mid_shoulder = mid(out.l_shoulder, out.r_shoulder)
  return Object.values(out).some(Boolean) ? out : null
}

function mid(a: Pt | null, b: Pt | null): Pt | null {
  return a && b ? [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] : null
}

/**
 * Body-relative coordinates: centred on the hips, scaled by torso length, optionally mirrored
 * (x negated). This is the same normalisation the scorer uses, so figures of different body
 * sizes and camera distances can be drawn on top of each other.
 */
export function normalise(j: Joints, mirror = false): Joints | null {
  const hip = j.mid_hip
  const sho = j.mid_shoulder
  if (!hip || !sho) return null
  const torso = Math.hypot(sho[0] - hip[0], sho[1] - hip[1])
  if (torso < 1e-6) return null
  const out: Joints = {}
  for (const [k, p] of Object.entries(j)) {
    out[k] = p ? [((mirror ? -1 : 1) * (p[0] - hip[0])) / torso, (p[1] - hip[1]) / torso] : null
  }
  return out
}

/** Ref limb name -> the comparison limb it was scored against (labels swap when mirrored). */
export function compLimbFor(refLimb: string, mirrored: boolean): string {
  if (!mirrored) return refLimb
  if (refLimb.startsWith('l_')) return 'r_' + refLimb.slice(2)
  if (refLimb.startsWith('r_')) return 'l_' + refLimb.slice(2)
  return refLimb
}

export const NEUTRAL = '#e4e4e7' // zinc-200
const OK = '#22c55e'
const WARN = '#f59e0b'
const BAD = '#ef4444'

/** Angle error -> colour, using the scorer's own tolerances (free below theta_free, 0 at theta_max). */
export function errorColor(err: number | null | undefined, results: Results): string {
  if (err === null || err === undefined || Number.isNaN(err)) return NEUTRAL
  const free = (results.params.theta_free_deg as number) ?? 15
  const max = (results.params.theta_max_deg as number) ?? 45
  if (err <= free) return OK
  if (err < max) return WARN
  return BAD
}

/** Per ref-limb angle error at a ref frame. */
export function limbErrorsAt(results: Results, frame: number): Record<string, number | null> {
  const out: Record<string, number | null> = {}
  for (const [limb, series] of Object.entries(results.frames.limb_angle_err_deg)) out[limb] = series[frame] ?? null
  return out
}

/** Lag-corrected comparison frame that was scored against ref frame `frame`. */
export function matchedCompFrame(results: Results, frame: number): number {
  const lag = results.frames.lag_frames[frame] ?? 0
  return Math.max(0, Math.min(results.frames.t.length - 1, frame + lag))
}

export interface DrawStyle {
  /** Colour per limb name (in this skeleton's own labels). */
  limbColor(limb: string): string
  lineWidth: number
  jointRadius: number
  alpha?: number
  /** Thicken limbs drawn in this colour (the poorly matched ones). */
  emphasise?: (limb: string) => boolean
}

/** Draw a skeleton whose joints are already in canvas coordinates. */
export function drawSkeleton(ctx: CanvasRenderingContext2D, poses: Poses, j: Joints, style: DrawStyle): void {
  ctx.save()
  ctx.globalAlpha = style.alpha ?? 1
  ctx.lineCap = 'round'
  for (const [name, a, b] of poses.limbs) {
    const pa = j[a]
    const pb = j[b]
    if (!pa || !pb) continue
    ctx.strokeStyle = style.limbColor(name)
    ctx.lineWidth = style.emphasise?.(name) ? style.lineWidth * 1.8 : style.lineWidth
    ctx.beginPath()
    ctx.moveTo(pa[0], pa[1])
    ctx.lineTo(pb[0], pb[1])
    ctx.stroke()
  }
  ctx.fillStyle = NEUTRAL
  for (const name of poses.joints) {
    const p = j[name]
    if (!p) continue
    ctx.beginPath()
    ctx.arc(p[0], p[1], style.jointRadius, 0, 2 * Math.PI)
    ctx.fill()
  }
  ctx.restore()
}

/** Map every joint through f. */
export function mapJoints(j: Joints, f: (p: Pt) => Pt): Joints {
  const out: Joints = {}
  for (const [k, p] of Object.entries(j)) out[k] = p ? f(p) : null
  return out
}

/** Prepare a hi-dpi canvas sized to its CSS box; returns the context in CSS pixels. */
export function fitCanvas(el: HTMLCanvasElement): { ctx: CanvasRenderingContext2D; w: number; h: number } {
  const dpr = window.devicePixelRatio || 1
  const w = el.clientWidth
  const h = el.clientHeight
  if (el.width !== Math.round(w * dpr) || el.height !== Math.round(h * dpr)) {
    el.width = Math.round(w * dpr)
    el.height = Math.round(h * dpr)
  }
  const ctx = el.getContext('2d')!
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
  ctx.clearRect(0, 0, w, h)
  return { ctx, w, h }
}
