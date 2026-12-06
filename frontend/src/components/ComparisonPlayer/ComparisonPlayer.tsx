import { useEffect, useMemo, useState } from 'react'
import { Loader2, MousePointerClick, Pause, Play } from 'lucide-react'
import { getLimits, type SeedsRequest } from '../../api'
import type { Calibration, DancerPoses, Dancers, Poses, PoseTrack, Results, Segment } from '../../types'
import { LEVEL_COLOR, LEVEL_LABEL } from '../../syncColor'
import { RATING_LABEL, RATING_STYLE, verdict } from '../../calibration'
import { MomentCoaching } from '../explain/Coaching'
import CoachPanel from '../explain/CoachPanel'
import PairChips from '../explain/PairChips'
import { useCoaching } from '../explain/useCoaching'
import FreestylePanel from '../explain/FreestylePanel'
import WholeVideoNotes from '../explain/WholeVideoNotes'
import ScoreExplanation from '../explain/ScoreExplanation'
import SegmentDetail from '../explain/SegmentDetail'
import DancerOverlay from '../pose/DancerOverlay'
import PoseOverlay from '../pose/PoseOverlay'
import DancerBadges from './DancerBadges'
import DancerPicker from './DancerPicker'
import PartHeatmap from './PartHeatmap'
import { buildSyncTrack } from './syncTrack'
import SeedLayer, { type Point } from './SeedLayer'
import SegmentList from './SegmentList'
import Timeline from './Timeline'
import { useSyncedVideos } from './useSyncedVideos'
import { formatTime } from '../../format'

type Tab = 'coach' | 'moments' | 'score' | 'more'

/** Clicks on the dancers made on one frame (clicks closer in time than this count as the same moment). */
interface Moment {
  time: number
  reference: Point[]
  comparison: Point[]
}
const MOMENT_S = 0.3 // = SEED_MOMENT_S in dancecv/contract.py

interface Props {
  jobId: string
  /** Who is in each video; null (or one dancer per video) hides the dancer matching. */
  dancers: Dancers | null
  /** Selected pairing "<reference>-<comparison>" (0-based), or null for a job without dancer data. */
  pair: string | null
  /** A newly picked pairing is being scored. */
  pairBusy: boolean
  onPickPair(reference: number, comparison: number): void
  /** Re-track from clicks on the dancers and/or a new dancer count per video (see SeedsRequest). */
  onSeed(req: SeedsRequest): void
  /** A problem with the last request that leaves the results usable (e.g. a click nobody was under). */
  notice: { tone: 'error' | 'info'; text: string } | null
  onDismissNotice(): void
  results: Results
  poses: Poses | null
  /** Keypoints of every tracked dancer (several dancers only). */
  dancerPoses: DancerPoses | null
  calibration: Calibration | null
  referenceUrl: string
  comparisonUrl: string
  /** Reload results after a re-score (freestyle changes). */
  onRescored(): void
}

function tracksOf(v: DancerPoses['reference'] | undefined): PoseTrack[] | null {
  return v ? v.tracks.map((points) => ({ width: v.width, height: v.height, points })) : null
}

/** The two trimmed clips side by side, with a live in-sync colour, the flagged moments and why. */
export default function ComparisonPlayer({ jobId, dancers, pair, pairBusy, onPickPair, onSeed, notice, onDismissNotice, results, poses, dancerPoses, calibration, referenceUrl, comparisonUrl, onRescored }: Props) {
  const { refVideo, compVideo, playing, play, pause, seek, frame, time, duration } = useSyncedVideos(results.fps)
  const track = useMemo(() => buildSyncTrack(results), [results])
  const [mirrorComp, setMirrorComp] = useState(results.mirrored.global)
  const [audio, setAudio] = useState<'reference' | 'comparison'>('reference')
  const [showPoses, setShowPoses] = useState(true)
  const [tab, setTab] = useState<Tab>('coach')
  // Picking dancers by clicking on them. Clicks made on one frame form a "moment"; clicking everyone again at a later
  // moment corrects drift (each stretch of the video is tracked from the nearest moment's clicks).
  const [seeding, setSeeding] = useState(false)
  const [moments, setMoments] = useState<Moment[]>([])
  // How many dancers each video has: set here, and the most that can be clicked (one until set, as at upload).
  const current = { reference: dancers?.reference.max_people ?? 1, comparison: dancers?.comparison.max_people ?? 1 }
  const [counts, setCounts] = useState(current)
  const [maxCount, setMaxCount] = useState(4)
  const countsChanged = counts.reference !== current.reference || counts.comparison !== current.comparison
  const [selected, setSelected] = useState<number | null>(results.segments.length ? 0 : null)
  // Re-scoring can change the segments: fall back to none if the selection no longer exists.
  const selectedSegment = selected === null ? null : results.segments[selected] ?? null
  const coaching = useCoaching(jobId, results, pair)
  const [selRef, selComp] = pair ? pair.split('-').map(Number) : [0, 0]
  const multi = dancers && (dancers.reference.dancers.length > 1 || dancers.comparison.dancers.length > 1)
  const refTracks = useMemo(() => tracksOf(multi ? dancerPoses?.reference : undefined), [dancerPoses, multi])
  const compTracks = useMemo(() => tracksOf(multi ? dancerPoses?.comparison : undefined), [dancerPoses, multi])
  const rating = results.overall_score !== null && calibration ? verdict(results.overall_score, calibration) : null

  const level = track[Math.min(frame, track.length - 1)] ?? 'none'
  const color = LEVEL_COLOR[level]
  const activeSegment = results.segments.findIndex((s) => time >= s.start && time < s.end)

  // Space toggles play/pause.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== 'Space' || ['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes((e.target as HTMLElement).tagName)) return
      e.preventDefault()
      if (playing) pause()
      else play()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [playing, play, pause])

  const here = moments.find((m) => Math.abs(m.time - time) <= MOMENT_S) // the moment at the playhead, if any
  // Every moment must click the same number of dancers per video (the first moment sets it).
  const momentProblem = (['reference', 'comparison'] as const).map((side) => {
    const counts = moments.map((m) => m[side].length).filter((n) => n > 0)
    return counts.some((n) => n !== counts[0]) ? `${side === 'reference' ? 'Reference' : 'Your video'}: click the same number of dancers at every moment (${counts.join(', ')} clicked).` : null
  }).filter(Boolean)

  function startSeeding() {
    pause()
    setMoments([])
    setCounts(current)
    getLimits().then((l) => setMaxCount(l.max_dancers)).catch(() => {})
    setSeeding(true)
  }

  function setCount(side: 'reference' | 'comparison', n: number) {
    setCounts((c) => ({ ...c, [side]: n }))
    setMoments((cur) => cur.map((m) => ({ ...m, [side]: m[side].slice(0, n) }))) // drop clicks beyond the new number
  }

  function addSeed(which: 'reference' | 'comparison', p: Point) {
    setMoments((cur) => {
      const at = cur.find((m) => Math.abs(m.time - time) <= MOMENT_S)
      if (!at) return [...cur, { time, reference: [], comparison: [], [which]: [p] } as Moment].sort((a, b) => a.time - b.time)
      return cur.map((m) => (m === at ? { ...m, [which]: [...m[which], p] } : m))
    })
  }

  function applySeeds() {
    const ordered = [...moments].sort((a, b) => a.time - b.time)
    // Clicks pick the dancers; a changed number with no clicks tracks that many automatically ([] = automatic);
    // otherwise the video is left as it is (null).
    const side = (s: 'reference' | 'comparison') => {
      const all = ordered.flatMap((m) => m[s].map((p) => ({ time: m.time, ...p })))
      const changed = counts[s] !== current[s]
      return { seeds: all.length ? all : changed ? [] : null, count: all.length || changed ? counts[s] : undefined }
    }
    const ref = side('reference')
    const comp = side('comparison')
    onSeed({ reference: ref.seeds, comparison: comp.seeds, referenceDancers: ref.count, comparisonDancers: comp.count })
    setSeeding(false)
  }

  function selectSegment(s: Segment) {
    setSelected(results.segments.indexOf(s))
    seek(s.start)
  }

  const videoBox = 'relative overflow-hidden rounded-xl bg-stage transition-shadow duration-150'
  const glow = { boxShadow: `0 0 0 3px ${color}, 0 0 24px 1px ${color}55` }
  const videoH = 'h-[min(52vh,560px)] w-full object-contain'
  const tabs: { id: Tab; label: string; count?: number }[] = [
    { id: 'coach', label: 'Coach' },
    { id: 'moments', label: 'Moments', count: results.segments.length },
    { id: 'score', label: 'Score' },
    { id: 'more', label: 'More' },
  ]
  const chip = 'rounded-full px-2.5 py-0.5 text-xs font-medium'

  return (
    <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_400px] xl:grid-cols-[minmax(0,1fr)_440px]">
      {/* Left: the videos and timeline, always in view. */}
      <div className="min-w-0 space-y-4">
        <header className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <div className="flex items-baseline gap-1">
            <span className="font-display text-4xl font-extrabold tracking-[-1.5px] tabular-nums">
              {results.overall_score === null ? '—' : Math.round(results.overall_score)}
            </span>
            <span className="text-sm text-slate-400">/100</span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {rating && (
              <span className={`${chip} ring-1 ${RATING_STYLE[rating]}`}>{RATING_LABEL[rating]}</span>
            )}
            {results.global_shift_s != null && (
              <span className={`${chip} cursor-help bg-brand-soft text-brand`}
                title={`The whole video is ${Math.abs(results.global_shift_s).toFixed(2)} s ${results.global_shift_s > 0 ? 'late' : 'early'}. `
                  + 'This constant shift is removed before scoring'
                  + (results.overall_score_as_recorded != null
                    ? ` (score as recorded: ${Math.round(results.overall_score_as_recorded)})` : '') + '.'}>
                ⏱ {Math.abs(results.global_shift_s).toFixed(2)} s {results.global_shift_s > 0 ? 'late' : 'early'} overall
              </span>
            )}
            {results.overall_score_with_freestyle != null && (
              <span className={`${chip} bg-brand/15 text-brand`}>
                {Math.round(results.overall_score_with_freestyle)} with freestyle
              </span>
            )}
            {results.mirrored.global && <span className={`${chip} bg-slate-100 text-slate-600`}>Mirrored</span>}
            {results.alignment.warnings?.length ? (
              <span className={`${chip} cursor-help bg-amber-500/15 text-amber-700`}
                title={results.alignment.warnings.join('\n')}>
                ⚠ {results.alignment.warnings.length} alignment note{results.alignment.warnings.length > 1 ? 's' : ''}
              </span>
            ) : null}
          </div>
          <div className="ml-auto text-right text-xs text-slate-400">
            <button onClick={() => setTab('moments')} className="hover:text-ink">
              {results.segments.length} moment{results.segments.length === 1 ? '' : 's'} to fix
            </button>
          </div>
        </header>

        {notice && (
          <div role="alert" className={`flex items-start gap-2 rounded-xl px-3 py-2 text-xs ${
            notice.tone === 'error' ? 'bg-red-50 text-red-700' : 'bg-brand-soft text-slate-700'}`}>
            <span className="flex-1">{notice.text}</span>
            <button type="button" onClick={onDismissNotice} className="font-medium hover:underline">Dismiss</button>
          </div>
        )}
        {seeding && poses && (
          <div className="space-y-2 rounded-xl border border-brand/40 bg-brand-soft px-3 py-2.5 text-xs text-slate-600">
            <div>
              <span className="font-medium text-ink">Match up the dancers.</span> Set how many dancers are in each video,
              pause on a moment when everyone is in view, then click each dancer, in the order you want them numbered
              (up to that many). Anyone you don't click is ignored. If you change a number and don't click, that video
              is tracked automatically for that many people. If the tracking later drifts onto the wrong person, move to
              a later moment and click everyone again in the same order: each stretch of the video follows the nearest clicks.
            </div>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              {(['reference', 'comparison'] as const).map((side) => (
                <label key={side} className="flex items-center gap-1.5">
                  Dancers in {side === 'reference' ? 'the reference' : 'your video'}
                  <select value={counts[side]} onChange={(e) => setCount(side, Number(e.target.value))}
                    className="rounded-md bg-white px-1.5 py-0.5 ring-1 ring-slate-200">
                    {Array.from({ length: maxCount }, (_, i) => <option key={i} value={i + 1}>{i + 1}</option>)}
                  </select>
                </label>
              ))}
            </div>
            {moments.length > 0 && (
              <ul className="space-y-1">
                {moments.map((m) => (
                  <li key={m.time} className={`flex items-center gap-2 ${m === here ? 'font-medium text-ink' : ''}`}>
                    <button type="button" onClick={() => seek(m.time)} className="tabular-nums underline-offset-2 hover:underline">
                      {formatTime(m.time)}
                    </button>
                    <span>Reference {m.reference.length}/{counts.reference} · You {m.comparison.length}/{counts.comparison} clicked</span>
                    <button type="button" onClick={() => setMoments((cur) => cur.filter((x) => x !== m))}
                      className="ml-auto text-slate-400 hover:text-red-600">Remove</button>
                  </li>
                ))}
              </ul>
            )}
            {momentProblem.map((msg) => <div key={msg} className="text-red-600">{msg}</div>)}
            <div className="flex flex-wrap gap-2">
              <button type="button" onClick={applySeeds} disabled={(!moments.length && !countsChanged) || momentProblem.length > 0}
                className="rounded-lg bg-brand px-3 py-1.5 font-semibold text-white disabled:opacity-40">Match up these dancers</button>
              <button type="button" onClick={() => setMoments([])}
                className="rounded-lg bg-white px-3 py-1.5 ring-1 ring-slate-200 hover:ring-brand">Clear clicks</button>
              <button type="button" onClick={() => setSeeding(false)}
                className="rounded-lg bg-white px-3 py-1.5 ring-1 ring-slate-200 hover:ring-brand">Cancel</button>
            </div>
          </div>
        )}
        {dancers && multi && (
          <DancerPicker dancers={dancers} reference={selRef} comparison={selComp} busy={pairBusy} onChange={onPickPair} />
        )}

        <div className="grid grid-cols-2 gap-3">
          <figure className="space-y-1.5">
            <div className={videoBox} style={glow}>
              <video ref={refVideo} src={referenceUrl} muted={audio !== 'reference'} playsInline preload="auto"
                className={videoH} />
              {poses && showPoses && (
                <PoseOverlay poses={poses} results={results} which="reference" frame={frame} flipped={false} />
              )}
              {poses && showPoses && refTracks && (
                <DancerOverlay poses={poses} tracks={refTracks} selected={selRef} frame={frame} flipped={false} />
              )}
              {seeding && poses && (
                <SeedLayer width={poses.reference.width} height={poses.reference.height} points={here?.reference ?? []}
                  flipped={false} max={counts.reference} onAdd={(p) => addSeed('reference', p)} />
              )}
              {!seeding && dancers && poses && dancers.reference.dancers.length > 1 && (
                <DancerBadges dancers={dancers.reference} width={poses.reference.width} height={poses.reference.height}
                  frame={frame} selected={selRef} flipped={false} onPick={(id) => onPickPair(id, selComp)} />
              )}
            </div>
            <figcaption className="text-xs text-slate-400">Reference</figcaption>
          </figure>
          <figure className="space-y-1.5">
            <div className={videoBox} style={glow}>
              <video ref={compVideo} src={comparisonUrl} muted={audio !== 'comparison'} playsInline preload="auto"
                className={videoH} style={mirrorComp ? { transform: 'scaleX(-1)' } : undefined} />
              {poses && showPoses && (
                <PoseOverlay poses={poses} results={results} which="comparison" frame={frame} flipped={mirrorComp} />
              )}
              {poses && showPoses && compTracks && (
                <DancerOverlay poses={poses} tracks={compTracks} selected={selComp} frame={frame} flipped={mirrorComp} />
              )}
              {seeding && poses && (
                <SeedLayer width={poses.comparison.width} height={poses.comparison.height} points={here?.comparison ?? []}
                  flipped={mirrorComp} max={counts.comparison} onAdd={(p) => addSeed('comparison', p)} />
              )}
              {!seeding && dancers && poses && dancers.comparison.dancers.length > 1 && (
                <DancerBadges dancers={dancers.comparison} width={poses.comparison.width} height={poses.comparison.height}
                  frame={frame} selected={selComp} flipped={mirrorComp} onPick={(id) => onPickPair(selRef, id)} />
              )}
            </div>
            <figcaption className="flex items-center justify-between text-xs text-slate-400">
              You
              <span className="rounded-full px-2 py-0.5 font-medium text-white transition-colors"
                style={{ backgroundColor: color }} title="How in sync you are at this moment">
                {LEVEL_LABEL[level]}
              </span>
            </figcaption>
          </figure>
        </div>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <button onClick={playing ? pause : play} aria-label={playing ? 'Pause' : 'Play'}
            className="grid size-10 place-items-center rounded-full bg-brand text-white transition-transform hover:scale-105">
            {playing ? <Pause size={18} fill="currentColor" /> : <Play size={18} fill="currentColor" className="translate-x-px" />}
          </button>
          <span className="text-sm tabular-nums text-slate-500">
            {formatTime(time)} <span className="text-slate-400">/ {formatTime(duration)}</span>
          </span>
          <div className="ml-auto flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-500">
            <label className="flex items-center gap-1.5">
              Sound
              <select value={audio} onChange={(e) => setAudio(e.target.value as typeof audio)}
                className="rounded-md bg-slate-100 px-1.5 py-0.5">
                <option value="reference">Reference</option>
                <option value="comparison">You</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5">
              <input type="checkbox" checked={mirrorComp} onChange={(e) => setMirrorComp(e.target.checked)} />
              Mirror
            </label>
            {poses && (
              <button type="button" onClick={startSeeding} disabled={seeding || pairBusy}
                title="Set how many dancers there are and click on each one to tell the tracker who to follow"
                className="flex items-center gap-1 rounded-md bg-slate-100 px-2 py-0.5 hover:text-ink disabled:opacity-50">
                {pairBusy ? <Loader2 size={12} className="animate-spin" /> : <MousePointerClick size={12} />}
                {pairBusy ? 'Working…' : 'Match up dancers'}
              </button>
            )}
            {poses && (
              <label className="flex items-center gap-1.5"
                title="Limbs coloured by match: green ok, amber off, red wrong">
                <input type="checkbox" checked={showPoses} onChange={(e) => setShowPoses(e.target.checked)} />
                Skeletons
              </label>
            )}
          </div>
        </div>

        <Timeline track={track} fps={results.fps} duration={duration} time={time}
          segments={results.segments} freestyle={results.freestyle_segments} onSeek={seek} />
        <details className="group rounded-xl border border-line px-3 py-2">
          <summary className="cursor-pointer select-none text-xs text-slate-500 hover:text-ink">
            Body parts over time <span className="text-slate-400">: which limb was off, and when</span>
          </summary>
          <div className="pt-2">
            <PartHeatmap results={results} duration={duration} time={time} selected={selectedSegment} onSeek={seek} />
          </div>
        </details>
      </div>

      {/* Right: one panel, one thing at a time. Tabs stay mounted so the chat survives switching. */}
      <aside className="flex h-[80vh] min-w-0 flex-col overflow-hidden rounded-[14px] border border-line bg-white shadow-[0_3px_6px_#27244108] lg:sticky lg:top-4 lg:h-[calc(100vh-6rem)]">
        <nav className="m-3 mb-0 flex shrink-0 gap-1 rounded-[7px] border border-[#eeeff4] bg-[#f4f5f8] p-[3px]" role="tablist">
          {tabs.map((t) => (
            <button key={t.id} role="tab" aria-selected={tab === t.id} onClick={() => setTab(t.id)}
              className={`flex flex-1 items-center justify-center gap-1.5 rounded-[5px] px-2 py-2 text-xs transition-colors ${
                tab === t.id ? 'bg-white font-medium text-[#595069] shadow-[0_1px_4px_#24293812]' : 'text-[#858b9a] hover:text-ink'}`}>
              {t.label}
              {t.count ? <span className="rounded-full bg-red-500/20 px-1.5 text-[10px] tabular-nums text-red-700">{t.count}</span> : null}
            </button>
          ))}
        </nav>

        <div className="@container min-h-0 flex-1" hidden={tab !== 'coach'}>
          <CoachPanel key={pair} jobId={jobId} pair={pair} pairPicker={dancers && multi ? <PairChips dancers={dancers} reference={selRef} comparison={selComp} busy={pairBusy} onChange={onPickPair} /> : null} results={results} coaching={coaching} time={time} onSeek={seek} />
        </div>

        <div className="@container min-h-0 flex-1 space-y-4 overflow-y-auto p-4" hidden={tab !== 'moments'}>
          <WholeVideoNotes results={results} />
          <SegmentList segments={results.segments} activeIndex={activeSegment} selectedIndex={selected}
            onSelect={selectSegment} />
          {selectedSegment && selected !== null && (
            <SegmentDetail key={selected} coach={<MomentCoaching coaching={coaching} moment={selected + 1} />}
              results={results} poses={poses} segment={selectedSegment} index={selected} onSeek={seek}
              onPrev={selected > 0 ? () => selectSegment(results.segments[selected - 1]) : undefined}
              onNext={selected < results.segments.length - 1 ? () => selectSegment(results.segments[selected + 1]) : undefined} />
          )}
        </div>

        <div className="@container min-h-0 flex-1 overflow-y-auto p-4" hidden={tab !== 'score'}>
          <ScoreExplanation results={results} calibration={calibration} />
        </div>

        <div className="@container min-h-0 flex-1 space-y-4 overflow-y-auto p-4" hidden={tab !== 'more'}>
          <FreestylePanel jobId={jobId} pair={pair} results={results} time={time} duration={duration} onSeek={seek}
            onRescored={onRescored} />
        </div>
      </aside>
    </div>
  )
}
