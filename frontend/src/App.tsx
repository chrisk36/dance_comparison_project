import { useEffect, useState } from 'react'
import { Activity } from 'lucide-react'
import { addPair, getCalibration, getDancerPoses, getDancers, getJob, getPoses, getResults, mediaUrl, putSeeds } from './api'
import ComparisonPlayer from './components/ComparisonPlayer/ComparisonPlayer'
import LoadingScreen from './components/LoadingScreen'
import UploadPanel from './components/UploadPanel'
import type { Calibration, DancerPoses, Dancers, JobStatus, Poses, Results, Seed } from './types'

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
  const [dancers, setDancers] = useState<Dancers | null>(null)
  const [pair, setPair] = useState<string | null>(null) // "<reference>-<comparison>"; null for jobs without dancer data
  const [ready, setReady] = useState(false) // the job is done: results can be loaded
  const [pairBusy, setPairBusy] = useState(false)
  const [dancerPoses, setDancerPoses] = useState<DancerPoses | null>(null)
  // Something to tell the user that leaves the current results usable: a problem, or what a request changed.
  const [notice, setNotice] = useState<{ tone: 'error' | 'info'; text: string } | null>(null)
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
    setDancerPoses(null)
    setDancers(null)
    setPair(null)
    setReady(false)
    setNotice(null)
    setError(null)
  }

  // Re-track from clicks on the dancers; everything is re-scored, so reload who is who afterwards.
  async function seedDancers(seeds: { reference: Seed[] | null; comparison: Seed[] | null }) {
    if (!jobId || pairBusy) return
    setPairBusy(true)
    setNotice(null)
    try {
      await putSeeds(jobId, seeds)
      let s: JobStatus
      for (;;) {
        await new Promise((res) => setTimeout(res, 500))
        s = await getJob(jobId)
        if (s.status === 'error') throw new Error(s.error ?? 'Following the dancers failed')
        if (s.status === 'done') break
      }
      if (s.error) { // the clicks weren't usable; the earlier results are unchanged
        return void setNotice({ tone: 'error', text: `Nothing changed. ${s.error}` })
      }
      const d = await getDancers(jobId)
      setDancers(d)
      setPair(d?.primary ?? null)
      setVersion((v) => v + 1)
      const key = d?.primary
      const now = d?.pairs.find((p) => `${p.reference}-${p.comparison}` === key)?.overall_score
      const was = results?.overall_score
      const tracked = (v: { dancers: unknown[] } | undefined) => v?.dancers.length ?? 0
      setNotice({
        tone: 'info',
        text: `Tracking restarted from your clicks: ${tracked(d?.reference)} dancer(s) in the reference, ${tracked(d?.comparison)} in yours. `
          + (now == null ? '' : was != null && Math.round(was) !== Math.round(now)
            ? `Score ${Math.round(was)} → ${Math.round(now)}.`
            : `Score ${Math.round(now)} (the people you picked are the ones already being compared, so it is the same).`),
      })
    } catch (err) {
      setNotice({ tone: 'error', text: err instanceof Error ? err.message : String(err) })
    } finally {
      setPairBusy(false)
    }
  }

  // Pick a reference/comparison dancer pairing; one that isn't scored yet is scored first (a few seconds).
  async function pickPair(r: number, c: number) {
    if (!jobId || pairBusy) return
    const key = `${r}-${c}`
    if (key === pair) return
    if (!dancers?.pairs.some((p) => p.reference === r && p.comparison === c)) {
      setPairBusy(true)
      try {
        await addPair(jobId, r, c)
        for (;;) {
          await new Promise((res) => setTimeout(res, 500))
          const s = await getJob(jobId)
          if (s.status === 'error') throw new Error(s.error ?? 'Scoring this pairing failed')
          if (s.status === 'done') break
        }
        setDancers(await getDancers(jobId))
      } catch (err) {
        setError(String(err))
        return
      } finally {
        setPairBusy(false)
      }
    }
    setPair(key)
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
          // Dancer data and calibration are optional extras: the player works without them.
          const [d, c] = await Promise.all([getDancers(jobId).catch(() => null), getCalibration().catch(() => null)])
          if (cancelled) return
          setDancers(d)
          setCalibration(c)
          setPair((cur) => cur ?? d?.primary ?? null)
          setReady(true)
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

  // Load the selected pairing's results and keypoints (again after a re-score).
  useEffect(() => {
    if (!jobId || !ready) return
    let cancelled = false
    Promise.all([getResults(jobId, pair), getPoses(jobId, pair).catch(() => null),
      getDancerPoses(jobId).catch(() => null)])
      .then(([r, p, dp]) => {
        if (cancelled) return
        setPoses(p)
        setDancerPoses(dp)
        setResults(r)
      })
      .catch((err) => !cancelled && setError(String(err)))
    return () => { cancelled = true }
  }, [jobId, ready, pair, version])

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
          dancers={dancers}
          pair={pair}
          pairBusy={pairBusy}
          onPickPair={pickPair}
          onSeed={seedDancers}
          notice={notice}
          onDismissNotice={() => setNotice(null)}
          results={results}
          poses={poses}
          dancerPoses={dancerPoses}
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
