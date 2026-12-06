/** 4.23 -> "0:04.2" */
export function formatTime(t: number): string {
  const m = Math.floor(t / 60)
  const s = t - m * 60
  return `${m}:${s.toFixed(1).padStart(4, '0')}`
}

/** "left_arm" -> "left arm" */
export function formatPart(part: string): string {
  return part.replace('_', ' ')
}

/**
 * Reference-labelled body part, plus the dancer's own side when they danced it mirrored:
 * "left_arm" -> "left arm (your right)". Use for data labelled by the reference's body
 * (per-part scores, heatmap rows); explanation text already names the dancer's own side.
 */
export function formatPartFor(part: string, mirrored: boolean): string {
  const label = formatPart(part)
  if (!mirrored) return label
  const own = label.startsWith('left') ? 'right' : label.startsWith('right') ? 'left' : null
  return own ? `${label} (your ${own})` : label
}
