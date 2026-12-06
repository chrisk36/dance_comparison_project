import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowUp, MapPin, RotateCcw, Sparkles } from 'lucide-react'
import { askCoach } from '../../api'
import { formatTime } from '../../format'
import type { ChatReply, ChatTurn, Results } from '../../types'
import { CoachOverview, MomentCoaching, TipItem } from './Coaching'
import { factIndex } from './factIndex'
import type { CoachingHandle } from './useCoaching'

interface Message extends ChatTurn {
  /** Where the viewer was when they asked. */
  time?: number
  reply?: Omit<ChatReply, 'text'>
}

interface Props {
  jobId: string
  /** Dancer pairing being coached (its own chat history). */
  pair?: string | null
  /** Which dancers this coaching is about, e.g. "Reference 1 ↔ You 2"; only given when a video has several. */
  pairLabel?: string | null
  results: Results
  coaching: CoachingHandle
  time: number
  onSeek(t: number): void
}

const SUGGESTIONS = ['What am I doing wrong here?', 'What should I fix first?', 'How do I get a higher score?']
const MAX_HISTORY = 20

function loadChat(jobId: string): Message[] {
  try {
    const saved = JSON.parse(localStorage.getItem(`chat:${jobId}`) ?? '[]')
    return Array.isArray(saved) ? saved : []
  } catch {
    return []
  }
}

/** The Coach tab: tips for the moment on screen, the overall picture, and a chat that knows where you are. */
export default function CoachPanel({ jobId, pair, pairLabel, results, coaching, time, onSeek }: Props) {
  const chatKey = pair ? `${jobId}:${pair}` : jobId
  const [messages, setMessages] = useState<Message[]>(() => loadChat(chatKey))
  const [draft, setDraft] = useState('')
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const scroller = useRef<HTMLDivElement>(null)
  const done = coaching.state?.status === 'done' ? coaching.state : null
  const facts = useMemo(() => (done ? factIndex(done.coaching) : {}), [done])

  const segIndex = results.segments.findIndex((s) => time >= s.start && time < s.end)
  const moment = segIndex >= 0 ? segIndex + 1 : null
  const segment = segIndex >= 0 ? results.segments[segIndex] : null

  useEffect(() => {
    localStorage.setItem(`chat:${chatKey}`, JSON.stringify(messages.slice(-MAX_HISTORY * 2)))
  }, [chatKey, messages])

  useEffect(() => {
    scroller.current?.scrollTo({ top: scroller.current.scrollHeight, behavior: 'smooth' })
  }, [messages.length, pending])

  async function send(text: string) {
    const question = text.trim()
    if (!question || pending) return
    const asked: Message = { role: 'user', text: question, time }
    const next = [...messages, asked]
    setMessages(next)
    setDraft('')
    setError(null)
    setPending(true)
    try {
      const history = next.slice(-MAX_HISTORY).map(({ role, text }) => ({ role, text }))
      const { text: answer, ...reply } = await askCoach(jobId, history, time, null, pair)
      setMessages((m) => [...m, { role: 'assistant', text: answer, reply }])
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
      setMessages((m) => m.filter((x) => x !== asked))
      setDraft(question)
    } finally {
      setPending(false)
    }
  }

  return (
    <div className="flex h-full flex-col">
      <div ref={scroller} className="min-h-0 flex-1 space-y-5 overflow-y-auto p-4">
        {pairLabel && (
          <p className="text-[11px] text-slate-400" title="Coaching and chat are about this pairing. Pick another in Match dancers.">
            Coaching for <span className="font-medium text-slate-600">{pairLabel}</span>
          </p>
        )}
        <section className="space-y-2">
          <SectionTitle>At {formatTime(time)}</SectionTitle>
          {segment && moment ? (
            <div className="space-y-2">
              <button onClick={() => onSeek(segment.start)}
                className="text-xs text-slate-500 hover:text-ink">
                Moment {moment} of {results.segments.length} · {formatTime(segment.start)}–{formatTime(segment.end)} ↺
              </button>
              <MomentCoaching coaching={coaching} moment={moment} />
              {!done && <p className="text-xs text-slate-400">Tips for this moment appear once coaching is ready.</p>}
            </div>
          ) : (
            <p className="text-sm text-slate-500">
              {results.segments.length
                ? 'Nothing flagged here. Play on, or pick a red stretch on the timeline.'
                : 'No out-of-sync moments in this dance.'}
            </p>
          )}
        </section>

        <section className="space-y-2">
          <SectionTitle>Overall</SectionTitle>
          <CoachOverview coaching={coaching} />
        </section>

        <section className="space-y-3">
          <div className="flex items-center">
            <SectionTitle>Ask the coach</SectionTitle>
            {messages.length > 0 && (
              <button onClick={() => setMessages([])} title="Clear the conversation"
                className="ml-auto flex items-center gap-1 text-[11px] text-slate-400 hover:text-ink">
                <RotateCcw size={11} /> Clear
              </button>
            )}
          </div>
          {messages.length === 0 && (
            <p className="text-xs text-slate-400">
              The coach sees where you are in the video and the measured numbers (angles, timing, speed). It never
              sees the videos themselves.
            </p>
          )}
          <ul className="space-y-3">
            {messages.map((m, i) => (
              <li key={i} className={m.role === 'user' ? 'flex justify-end' : ''}>
                {m.role === 'user' ? (
                  <div className="max-w-[85%] rounded-2xl rounded-br-md bg-brand px-3 py-2 text-sm text-white">
                    {m.text}
                    {m.time !== undefined && (
                      <button onClick={() => onSeek(m.time!)} className="mt-0.5 block text-[10px] text-white/70 hover:text-white">
                        asked at {formatTime(m.time)}
                      </button>
                    )}
                  </div>
                ) : (
                  <Answer m={m} facts={facts} results={results} onSeek={onSeek} />
                )}
              </li>
            ))}
            {pending && (
              <li className="flex gap-1 px-1 py-2" aria-label="The coach is thinking">
                {[0, 150, 300].map((d) => (
                  <span key={d} className="size-1.5 animate-bounce rounded-full bg-slate-400" style={{ animationDelay: `${d}ms` }} />
                ))}
              </li>
            )}
          </ul>
          {error && <p className="text-xs text-red-600">{error}</p>}
        </section>
      </div>

      <form onSubmit={(e) => { e.preventDefault(); void send(draft) }}
        className="space-y-2 border-t border-line bg-page/60 p-3">
        {messages.length === 0 && (
          <div className="flex flex-wrap gap-1.5">
            {SUGGESTIONS.map((s) => (
              <button key={s} type="button" onClick={() => void send(s)} disabled={pending}
                className="rounded-full border border-slate-200 px-2.5 py-1 text-xs text-slate-600 hover:border-brand hover:text-white">
                {s}
              </button>
            ))}
          </div>
        )}
        <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
          <MapPin size={11} className="text-brand" />
          Asking about {formatTime(time)}{moment ? ` · moment ${moment}` : ''}
        </div>
        <div className="flex items-end gap-2 rounded-xl bg-white p-1.5 ring-1 ring-line focus-within:ring-brand/60">
          <textarea value={draft} onChange={(e) => setDraft(e.target.value)} rows={1} maxLength={4000}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                void send(draft)
              }
            }}
            placeholder="Ask about this part of the dance…"
            className="max-h-32 min-h-[2rem] flex-1 resize-none bg-transparent px-2 py-1.5 text-sm text-ink placeholder:text-slate-400 focus:outline-none" />
          <button type="submit" disabled={pending || !draft.trim()} aria-label="Send"
            className="grid size-8 place-items-center rounded-lg bg-brand text-white transition-opacity disabled:opacity-30">
            <ArrowUp size={16} />
          </button>
        </div>
      </form>
    </div>
  )
}

function SectionTitle({ children }: { children: React.ReactNode }) {
  return <h2 className="text-[10px] font-bold uppercase tracking-[2px] text-[#7864c8]">{children}</h2>
}

function Answer({ m, facts, results, onSeek }: {
  m: Message
  facts: ReturnType<typeof factIndex>
  results: Results
  onSeek(t: number): void
}) {
  const r = m.reply
  const seg = r?.moment ? results.segments[r.moment - 1] : undefined
  return (
    <div className="space-y-1.5 rounded-2xl rounded-bl-md bg-white px-3 py-2 ring-1 ring-line">
      <div className="flex items-center gap-1.5 text-[11px] text-brand">
        <Sparkles size={11} /> Coach
        {seg && (
          <button onClick={() => onSeek(seg.start)} className="text-slate-400 hover:text-ink">
            · moment {r!.moment} ({formatTime(seg.start)})
          </button>
        )}
      </div>
      {/* TipItem shows the cited facts one click away. */}
      <ul><TipItem tip={{ text: m.text, fact_ids: r?.fact_ids ?? [] }} facts={facts} /></ul>
      {r?.source === 'rules' && (
        <p className="text-[11px] text-slate-400" title={r.notes.join('\n')}>
          Rule-based answer{r.notes.length ? `: ${r.notes[0]}` : ''}
        </p>
      )}
    </div>
  )
}
