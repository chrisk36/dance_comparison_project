import { useCallback, useEffect, useState } from 'react'
import { getCoaching, requestCoaching } from '../../api'
import type { CoachingStatus, Results } from '../../types'

/** Loads coaching for a job, polls while it is being generated, refetches when results change. */
export function useCoaching(jobId: string, results: Results, pair?: string | null) {
  const [state, setState] = useState<CoachingStatus | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [version, setVersion] = useState(0) // bump to restart polling after a request

  useEffect(() => {
    let cancelled = false
    let timer: number | undefined
    const tick = () => getCoaching(jobId, pair).then((s) => {
      if (cancelled) return
      setState(s)
      if (s.status === 'running') timer = window.setTimeout(tick, 800)
    }).catch((e) => !cancelled && setError(String(e)))
    tick()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [jobId, pair, results, version]) // results change after a re-score -> the coaching may be stale

  const generate = useCallback(async (force: boolean) => {
    setError(null)
    setState({ status: 'running' })
    try {
      await requestCoaching(jobId, force, pair)
    } catch (e) {
      setError(String(e))
    }
    setVersion((v) => v + 1)
  }, [jobId, pair])

  return { state, error, generate }
}

export type CoachingHandle = ReturnType<typeof useCoaching>
