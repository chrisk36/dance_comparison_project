// Landing page + upload form, restored from the original "motion" frontend (commit 324b125)
// and wired to the new pipeline: call onJobCreated(jobId) once POST /api/jobs returns.
// Styles live in motion.css, scoped under .motion so they don't affect the results view.
import { useEffect, useState } from 'react'
import { Activity, AlertCircle, ArrowRight, FileVideo, Link, Upload, Waves } from 'lucide-react'
import { createJob, getLimits, type VideoSource } from '../api'
import type { Limits } from '../types'
import './motion.css'

interface Props {
  onJobCreated(jobId: string): void
}

/** One slot's input: the active tab plus whatever was entered in either tab. */
interface SlotValue {
  mode: 'file' | 'link'
  file: File | null
  url: string
  /** People dancing in the video (each one is tracked and can be matched with a dancer in the other video). */
  dancers: number
}

const emptySlot = (): SlotValue => ({ mode: 'file', file: null, url: '', dancers: 1 })

function toSource(v: SlotValue): VideoSource | null {
  if (v.mode === 'file') return v.file ? { file: v.file } : null
  return v.url.trim() ? { url: v.url.trim() } : null
}

export default function UploadPanel({ onJobCreated }: Props) {
  const [reference, setReference] = useState<SlotValue>(emptySlot)
  const [comparison, setComparison] = useState<SlotValue>(emptySlot)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [limits, setLimits] = useState<Limits | null>(null)
  const refSource = toSource(reference)
  const compSource = toSource(comparison)

  useEffect(() => {
    getLimits().then(setLimits).catch(() => setLimits(null))
  }, [])

  async function submit(e: React.FormEvent) {
    e.preventDefault()
    if (!refSource || !compSource) return
    setBusy(true)
    setError(null)
    try {
      onJobCreated(await createJob(refSource, compSource, { reference: reference.dancers, comparison: comparison.dancers }))
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setBusy(false)
    }
  }

  return (
    <div className="motion">
      <header>
        <a className="brand" href="/">
          <span><Activity size={23} /></span>motion<span className="beta">LAB</span>
        </a>
        <div className="header-right"><span className="status-dot" />Dance comparison workspace</div>
      </header>
      <main>
        <div className="eyebrow">THE FIRST STEP TO MOVING IN SYNC</div>
        <div className="hero">
          <div>
            <h1>Two videos.<br /><span>One shared rhythm.</span></h1>
            <p>
              Align your dance videos by their audio, track every move,<br className="desktop" /> and get a
              score with coaching on what to fix.
            </p>
          </div>
          <div className="wave-art" aria-hidden="true">
            {Array.from({ length: 39 }, (_, i) => (
              <i key={i} style={{ height: 18 + Math.abs(Math.sin(i * 0.67) * Math.cos(i * 0.23)) * 110 + 'px' }} />
            ))}
          </div>
        </div>
        <div className="workflow">
          <span className="active"><b>1</b> Add videos</span><i />
          <span className={busy ? 'active' : ''}><b>2</b> Align &amp; track</span><i />
          <span><b>3</b> Score &amp; coach</span>
          <small>DANCE SYNC / V2.0</small>
        </div>
        <form onSubmit={submit}>
          <div className="slots">
            <Slot title="Reference video" tag="A" role="The original" value={reference} onChange={setReference} disabled={busy} limits={limits} />
            <Slot title="Comparison video" tag="B" role="Your take" value={comparison} onChange={setComparison} disabled={busy} limits={limits} />
          </div>
          <div className="action-row">
            <div>
              <Waves size={21} />
              <span>Same soundtrack. Different moves.<small>Use clips with the same music at the same playback speed.</small></span>
            </div>
            <button className="primary" disabled={busy || !refSource || !compSource}>
              {busy ? <><span className="spinner" />Uploading…</> : <>Compare videos <ArrowRight size={18} /></>}
            </button>
          </div>
        </form>
        {error && <div className="error" role="alert"><AlertCircle size={18} />{error}</div>}
        <section className="explanation">
          <div>
            <span>01 / FIND THE MATCH</span>
            <h3>Let the audio lead.</h3>
            <p>Cross-correlation finds the time offset between your two soundtracks and trims both to the shared part.</p>
          </div>
          <div>
            <span>02 / TRACK THE MOVES</span>
            <h3>Pose by pose.</h3>
            <p>Body keypoints are tracked in every frame, normalized for size and position, and compared joint by joint.</p>
          </div>
          <div>
            <span>03 / KNOW WHAT TO FIX</span>
            <h3>Score and coaching.</h3>
            <p>See where you drift on the timeline, which body parts are off, and get advice on what to work on.</p>
          </div>
        </section>
        <footer>
          <span><Activity size={14} /> motion lab</span>
          <span>Audio first. Movement next.</span>
          <span>Alignment · pose scoring · coaching</span>
        </footer>
      </main>
    </div>
  )
}

interface SlotProps {
  title: string
  tag: 'A' | 'B'
  role: string
  value: SlotValue
  onChange(v: SlotValue): void
  disabled: boolean
  limits: Limits | null
}

const TABS = [['file', Upload, 'Upload video'], ['link', Link, 'TikTok link']] as const

/** Seconds as "3 sec" / "3 min". */
function duration(s: number): string {
  return s >= 60 && s % 60 === 0 ? `${s / 60} min` : `${s} sec`
}

function Slot({ title, tag, role, value, onChange, disabled, limits }: SlotProps) {
  const [over, setOver] = useState(false)
  const [preview, setPreview] = useState('')
  const { file } = value

  useEffect(() => {
    if (!file) {
      setPreview('')
      return
    }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  // A dropped file goes to the upload tab; a dropped link (e.g. dragged from a browser tab) to the link tab.
  function drop(e: React.DragEvent) {
    e.preventDefault()
    setOver(false)
    if (disabled) return
    const dropped = e.dataTransfer.files[0]
    if (dropped) return onChange({ ...value, mode: 'file', file: dropped })
    const url = e.dataTransfer.getData('text/uri-list').split('\n').find((x) => x && !x.startsWith('#'))
      || e.dataTransfer.getData('text/plain')
    if (url) onChange({ ...value, mode: 'link', url: url.trim() })
  }

  const ready = value.mode === 'file' ? !!file : !!value.url.trim()

  return (
    <section className="slot">
      <div className="slot-heading">
        <span className={'tag ' + tag}>{tag === 'A' ? '01' : '02'}</span>
        <h2>{title}</h2>
        <span className="role">{role}</span>
      </div>
      <div className="tabs">
        {TABS.map(([mode, Icon, label]) => (
          <button key={mode} type="button" disabled={disabled} className={value.mode === mode ? 'selected' : ''}
            onClick={() => onChange({ ...value, mode })}>
            <Icon size={15} />{label}
          </button>
        ))}
      </div>
      <div
        className={'drop ' + (over ? 'over' : '')}
        onDragOver={(e) => { e.preventDefault(); setOver(true) }}
        onDragLeave={() => setOver(false)}
        onDrop={drop}
      >
        {value.mode === 'link' ? (
          <div className="link-input">
            <div className="upload-icon"><Link size={25} /></div>
            <label htmlFor={'link-' + tag}>Paste or drop a TikTok video link</label>
            <input id={'link-' + tag} type="url" placeholder="https://www.tiktok.com/@…/video/…" value={value.url}
              disabled={disabled} onChange={(e) => onChange({ ...value, url: e.target.value })} />
            <small>Public videos only. If a link is unavailable, upload a copy.</small>
          </div>
        ) : file ? (
          <>
            <video className="source-preview" src={preview} controls preload="metadata" />
            <div className="file-name">
              <FileVideo size={16} />
              <span>{file.name}</span>
              <button type="button" disabled={disabled} onClick={() => onChange({ ...value, file: null })}>Remove</button>
            </div>
          </>
        ) : (
          <label className="upload-label">
            <div className="upload-icon"><Upload size={25} /></div>
            <strong>Drop your video here</strong>
            <span>or <em>browse files</em></span>
            <small>MP4, MOV, WebM{limits && ` · up to ${limits.max_upload_mb} MB`}</small>
            <input disabled={disabled} type="file" accept="video/*"
              onChange={(e) => onChange({ ...value, file: e.target.files?.[0] ?? null })} />
          </label>
        )}
      </div>
      <label className="dancers-row">
        Dancers in this video
        <select value={value.dancers} disabled={disabled}
          onChange={(e) => onChange({ ...value, dancers: Number(e.target.value) })}>
          {Array.from({ length: limits?.max_dancers ?? 4 }, (_, i) => <option key={i} value={i + 1}>{i + 1}</option>)}
        </select>
        {value.dancers > 1 && <small>Each dancer is scored; pick who matches whom after.</small>}
      </label>
      <div className="slot-foot">
        <span className={'dot ' + (ready ? 'ready' : '')} />
        {ready ? 'Ready to compare' : 'Waiting for a video'}
        {limits && <span>{duration(limits.min_video_seconds)} – {duration(limits.max_video_seconds)}</span>}
      </div>
    </section>
  )
}
