import { useEffect, useMemo, useState } from 'react'
import type { Calibration, Poses, Results, Segment } from '../../types'
import { LEVEL_COLOR, LEVEL_LABEL } from '../../syncColor'
import { RATING_LABEL, RATING_STYLE, verdict } from '../../calibration'
import AnnotationPanel from '../explain/AnnotationPanel'
import CoachingPanel, { MomentCoaching } from '../explain/Coaching'
import { useCoaching } from '../explain/useCoaching'
import FreestylePanel from '../explain/FreestylePanel'
import ScoreExplanation from '../explain/ScoreExplanation'
import SegmentDetail from '../explain/SegmentDetail'
import PoseOverlay from '../pose/PoseOverlay'
import PartHeatmap from './PartHeatmap'
import { buildSyncTrack } from './syncTrack'
import SegmentList from './SegmentList'
import Timeline from './Timeline'
import { useSyncedVideos } from './useSyncedVideos'

interface Props {
  jobId: string
  results: Results
  poses: Poses | null
  calibration: Calibration | null
  referenceUrl: string
  comparisonUrl: string
  /** Reload results after a re-score (freestyle changes). */
  onRescored(): void
}

/** The two trimmed clips side by side, with a live in-sync colour, the flagged moments and why. */
export default function ComparisonPlayer({ jobId, results, poses, calibration, referenceUrl, comparisonUrl, onRescored }: Props) {
  const { refVideo, compVideo, playing, play, pause, seek, frame, time, duration } = useSyncedVideos(results.fps)
  const track = useMemo(() => buildSyncTrack(results), [results])
  const [mirrorComp, setMirrorComp] = useState(results.mirrored.global)
  const [audio, setAudio] = useState<'reference' | 'comparison'>('reference')
  const [showPoses, setShowPoses] = useState(true)
  const [selected, setSelected] = useState<number | null>(results.segments.length ? 0 : null)
  // Re-scoring can change the segments: fall back to none if the selection no longer exists.
  const selectedSegment = selected === null ? null : results.segments[selected] ?? null
  const coaching = useCoaching(jobId, results)
  const rating = results.overall_score !== null && calibration ? verdict(results.overall_score, calibration) : null

  const level = track[Math.min(frame, track.length - 1)] ?? 'none'
  const color = LEVEL_COLOR[level]
  const activeSegment = results.segments.findIndex((s) => time >= s.start && time < s.end)

  // Space toggles play/pause.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== 'Space' || (e.target as HTMLElement).tagName === 'INPUT') return
      e.preventDefault()
      if (playing) pause()
      else play()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [playing, play, pause])

  function selectSegment(s: Segment) {
    setSelected(results.segments.indexOf(s))
    seek(s.start)
  }

  const videoBox = 'relative overflow-hidden rounded-xl bg-black transition-shadow duration-150'
  const glow = { boxShadow: `0 0 0 4px ${color}, 0 0 28px 2px ${color}66` }

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-center gap-4">
        <div>
          <div className="text-xs uppercase tracking-wide text-zinc-500">Overall</div>
          <div className="text-4xl font-semibold tabular-nums">
            {results.overall_score === null ? '—' : Math.round(results.overall_score)}
            <span className="text-lg text-zinc-500">/100</span>
          </div>
          {results.overall_score_with_freestyle != null && (
            <div className="text-xs text-violet-300">
              {Math.round(results.overall_score_with_freestyle)} with freestyle included
            </div>
          )}
        </div>
        <div
          className="rounded-full px-3 py-1 text-sm font-medium text-zinc-950 transition-colors"
          style={{ backgroundColor: color }}
        >
          {LEVEL_LABEL[level]}
        </div>
        {rating && (
          <div className={`rounded-full px-3 py-1 text-sm font-medium ring-1 ${RATING_STYLE[rating]}`}
            title={calibration?.provisional ? 'Provisional calibration: see "Why this score"' : undefined}>
            {RATING_LABEL[rating]}{calibration?.provisional ? '*' : ''}
          </div>
        )}
        {results.mirrored.global && (
          <div className="rounded-full bg-zinc-800 px-3 py-1 text-sm text-zinc-300">Mirrored dance detected</div>
        )}
        <div className="ml-auto text-right text-xs text-zinc-500">
          {results.segments.length} out-of-sync moment{results.segments.length === 1 ? '' : 's'}
          <br />
          audio offset {results.alignment.offset_seconds.toFixed(2)}s
        </div>
      </header>

      <div className="grid grid-cols-2 gap-4">
        <figure className="space-y-2">
          <div className={videoBox} style={glow}>
            <video ref={refVideo} src={referenceUrl} muted={audio !== 'reference'} playsInline preload="auto"
              className="h-[62vh] w-full object-contain" />
            {poses && showPoses && (
              <PoseOverlay poses={poses} results={results} which="reference" frame={frame} flipped={false} />
            )}
          </div>
          <figcaption className="text-sm text-zinc-400">Reference</figcaption>
        </figure>
        <figure className="space-y-2">
          <div className={videoBox} style={glow}>
            <video ref={compVideo} src={comparisonUrl} muted={audio !== 'comparison'} playsInline preload="auto"
              className="h-[62vh] w-full object-contain" style={mirrorComp ? { transform: 'scaleX(-1)' } : undefined} />
            {poses && showPoses && (
              <PoseOverlay poses={poses} results={results} which="comparison" frame={frame} flipped={mirrorComp} />
            )}
          </div>
          <figcaption className="text-sm text-zinc-400">Comparison</figcaption>
        </figure>
      </div>

      <div className="flex flex-wrap items-center gap-3">
        <button onClick={playing ? pause : play}
          className="w-24 rounded-lg bg-zinc-100 px-4 py-2 font-medium text-zinc-900">
          {playing ? 'Pause' : 'Play'}
        </button>
        <label className="flex items-center gap-2 text-sm text-zinc-300">
          Sound
          <select value={audio} onChange={(e) => setAudio(e.target.value as typeof audio)}
            className="rounded-md bg-zinc-800 px-2 py-1">
            <option value="reference">Reference</option>
            <option value="comparison">Comparison</option>
          </select>
        </label>
        <label className="flex items-center gap-2 text-sm text-zinc-300">
          <input type="checkbox" checked={mirrorComp} onChange={(e) => setMirrorComp(e.target.checked)} />
          Mirror comparison
        </label>
        {poses && (
          <label className="flex items-center gap-2 text-sm text-zinc-300">
            <input type="checkbox" checked={showPoses} onChange={(e) => setShowPoses(e.target.checked)} />
            Show skeletons
            <span className="text-xs text-zinc-500">(limbs coloured by match: green ok, amber off, red wrong)</span>
          </label>
        )}
      </div>

      <div className="space-y-2">
        <Timeline track={track} fps={results.fps} duration={duration} time={time}
          segments={results.segments} freestyle={results.freestyle_segments} onSeek={seek} />
        <PartHeatmap results={results} duration={duration} time={time} selected={selectedSegment} onSeek={seek} />
      </div>

      <ScoreExplanation results={results} calibration={calibration} />

      <CoachingPanel coaching={coaching} />

      <FreestylePanel jobId={jobId} results={results} time={time} duration={duration} onSeek={seek}
        onRescored={onRescored} />

      <section className="grid gap-4 lg:grid-cols-[16rem_1fr]">
        <div className="space-y-2">
          <h2 className="text-sm font-medium text-zinc-300">Out-of-sync moments</h2>
          <SegmentList segments={results.segments} activeIndex={activeSegment} selectedIndex={selected}
            onSelect={selectSegment} />
        </div>
        {selectedSegment && selected !== null && (
          <SegmentDetail key={selected} coach={<MomentCoaching coaching={coaching} moment={selected + 1} />}
            results={results} poses={poses} segment={selectedSegment} index={selected} onSeek={seek}
            onPrev={selected > 0 ? () => selectSegment(results.segments[selected - 1]) : undefined}
            onNext={selected < results.segments.length - 1 ? () => selectSegment(results.segments[selected + 1]) : undefined} />
        )}
      </section>

      <AnnotationPanel jobId={jobId} segments={results.segments} calibration={calibration} time={time}
        duration={duration} onSeek={seek} />
    </div>
  )
}
