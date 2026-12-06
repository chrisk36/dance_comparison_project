import type { Coaching, Fact } from '../../types'

/** Every measured fact in a coaching result, by id. */
export function factIndex(c: Coaching): Record<string, Fact> {
  const all = [...c.facts.overall, ...c.facts.moments.flatMap((m) => m.facts)]
  return Object.fromEntries(all.map((f) => [f.id, f]))
}
