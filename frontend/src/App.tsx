import { useEffect, useState } from 'react'
import { Activity } from 'lucide-react'
import { getCalibration, getJob, getPoses, getResults, mediaUrl } from './api'
import ComparisonPlayer from './components/ComparisonPlayer/ComparisonPlayer'
import LoadingScreen from './components/LoadingScreen'
import UploadPanel from './components/UploadPanel'
import type { Calibration, JobStatus, Poses, Results } from './types'

// The job id lives in the URL (?job=…) so a reload or shared link reopens the results.
function jobFromUrl(): string | null {
  return new URLSearchParams(window.location.search).get('job')
}

export default function App() {
  const [jobId, setJobId] = useState<string | null>(jobFromUrl)
  const [status, setStatus] = useState<JobStatus | null>(null)
  const [results, setResults] = useState<Results | null>(null)
  const [poses, setPoses] = useState<Poses | null>(null)
  const [calibration, setCalibration] = useState<Calibration | null>(null)
  const [version, setVersion] = useState(0) // bump to reload results after a re-score
  const [error, setError] = useState<string | null>(null)

  function startJob(id: string) {
    window.history.pushState(null, '', `?job=${id}`)
    setJobId(id)
  }

  function reset() {
    window.history.pushState(null, '', window.location.pathname)
    setJobId(null)
    setStatus(null)
    setResults(null)
    setPoses(null)
    setError(null)
  }

  // Poll the job until it is done, then load results.
  useEffect(() => {
    if (!jobId) return
    let cancelled = false
    let timer: number | undefined
    const poll = async () => {
      try {
        const s = await getJob(jobId)
        if (cancelled) return
        setStatus(s)
        if (s.status === 'done') {
          // Pose data and calibration are optional extras: the player works without them.
          const [r, p, c] = await Promise.all([getResults(jobId), getPoses(jobId).catch(() => null),
            getCalibration().catch(() => null)])
          if (cancelled) return
          setPoses(p)
          setCalibration(c)
          setResults(r)
        }
        else if (s.status === 'error') setError(s.error ?? 'Analysis failed')
        else timer = window.setTimeout(poll, 800)
      } catch (err) {
        if (!cancelled) setError(String(err))
      }
    }
    poll()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [jobId, version])

  // Landing page (restored "motion" design) is full-width with its own header.
  if (!jobId) return <UploadPanel onJobCreated={startJob} />

  return (
    <div className="min-h-screen">
      <header className="flex h-[72px] items-center justify-between border-b border-line bg-white px-[4%]">
        <button onClick={reset} className="flex items-center gap-2.5 font-display text-2xl font-extrabold tracking-[-1px]">
          <span className="grid size-[34px] place-items-center rounded-[10px] bg-brand text-white"><Activity size={22} /></span>
          motion
          <span className="rounded border border-[#dedee7] px-1 py-0.5 font-sans text-[10px] font-normal tracking-[1px] text-[#777c8c]">LAB</span>
        </button>
        <button onClick={reset}
          className="rounded-lg bg-brand px-4 py-2.5 text-xs font-semibold text-white shadow-[0_4px_10px_#7250d322] hover:bg-brand-dark">
          + New comparison
        </button>
      </header>
      <div className="mx-auto max-w-[1500px] px-5 py-5">

      {error && (
        <div className="mx-auto max-w-lg pt-20">
          <div className="rounded-[14px] border border-line bg-white p-8 shadow-sm">
            <div className="text-xs font-semibold uppercase tracking-[0.2em] text-red-700/80">Couldn't compare these videos</div>
            <p className="mt-3 text-ink">{error}</p>
            <button onClick={reset} className="mt-6 rounded-lg bg-brand px-4 py-2 text-sm font-medium text-white">
              Try other videos
            </button>
          </div>
        </div>
      )}

      {!error && !results && <LoadingScreen status={status} />}

      {results && (
        <ComparisonPlayer
          jobId={jobId}
          results={results}
          poses={poses}
          calibration={calibration}
          referenceUrl={mediaUrl(jobId, 'reference')}
          comparisonUrl={mediaUrl(jobId, 'comparison')}
          onRescored={() => setVersion((v) => v + 1)}
        />
      )}
      </div>
    </div>
  )
}
