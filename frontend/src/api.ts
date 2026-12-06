// Thin client for the FastAPI backend (endpoints: server/app.py).
import type { Calibration, ChatReply, ChatTurn, CoachingStatus, DancerPoses, Dancers, FreestyleMarks, JobStatus, Limits, Poses, Results, Seed } from './types'

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText
    try {
      detail = (await res.json()).detail ?? detail
    } catch {
      /* not JSON */
    }
    throw new Error(`${res.status}: ${detail}`)
  }
  return res.json() as Promise<T>
}

/** One video for a job: an uploaded file or a public TikTok link (the server downloads it). */
export type VideoSource = { file: File } | { url: string }

/** Which dancer pairing an endpoint is about: "<reference>-<comparison>" (0-based); none = the default one. */
const q = (pair?: string | null) => (pair ? `?pair=${pair}` : '')

export async function createJob(reference: VideoSource, comparison: VideoSource): Promise<string> {
  const body = new FormData()
  for (const [name, source] of [['reference', reference], ['comparison', comparison]] as const) {
    if ('file' in source) body.append(name, source.file)
    else body.append(`${name}_url`, source.url)
  }
  const res = await fetch('/api/jobs', { method: 'POST', body })
  return (await json<{ job_id: string }>(res)).job_id
}

/** Upload limits (dancecv/config.py), shown on the upload form. */
export async function getLimits(): Promise<Limits> {
  return json(await fetch('/api/limits'))
}

export async function getJob(jobId: string): Promise<JobStatus> {
  return json(await fetch(`/api/jobs/${jobId}`))
}

export async function getResults(jobId: string, pair?: string | null): Promise<Results> {
  return json(await fetch(`/api/jobs/${jobId}/results${q(pair)}`))
}

/** The two clips are the same for every pairing, so the URL has no pair (the video isn't reloaded on a switch). */
export function mediaUrl(jobId: string, kind: 'reference' | 'comparison'): string {
  return `/api/jobs/${jobId}/media/${kind}`
}

/** Who is in each video and which pairings are scored; null for jobs scored before several dancers existed. */
export async function getDancers(jobId: string): Promise<Dancers | null> {
  const res = await fetch(`/api/jobs/${jobId}/dancers`)
  if (res.status === 404) return null
  return json(res)
}

/**
 * Matches up the dancers of a video by clicks (dancer N = Nth click); null leaves a video as it is, [] goes back to
 * automatic. Re-tracks and re-scores everything: poll getJob until done. A job that ends "done" with an `error`
 * could not use the clicks and kept its earlier results.
 */
export interface SeedsRequest {
  reference: Seed[] | null
  comparison: Seed[] | null
  /** How many dancers each video has (the most that can be clicked); without clicks, tracks that many automatically. */
  referenceDancers?: number
  comparisonDancers?: number
}

export async function putSeeds(jobId: string, req: SeedsRequest): Promise<void> {
  await json(await fetch(`/api/jobs/${jobId}/seeds`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ reference: req.reference, comparison: req.comparison,
      reference_dancers: req.referenceDancers, comparison_dancers: req.comparisonDancers }),
  }))
}

/** Keypoints of every tracked dancer; null when each video has one dancer. */
export async function getDancerPoses(jobId: string): Promise<DancerPoses | null> {
  const res = await fetch(`/api/jobs/${jobId}/dancer-poses`)
  if (res.status === 404) return null
  return json(res)
}

/** Scores another pairing (0-based dancer numbers); poll getJob until done, then reload getDancers. */
export async function addPair(jobId: string, reference: number, comparison: number): Promise<{ started: boolean }> {
  return json(await fetch(`/api/jobs/${jobId}/pairs`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ reference, comparison }),
  }))
}

/** Keypoints for the pose views; null for jobs scored before poses.json existed. */
export async function getPoses(jobId: string, pair?: string | null): Promise<Poses | null> {
  const res = await fetch(`/api/jobs/${jobId}/poses${q(pair)}`)
  if (res.status === 404) return null
  return json(res)
}

export async function getCalibration(): Promise<Calibration> {
  return json(await fetch('/api/calibration'))
}

export async function getFreestyle(jobId: string, pair?: string | null): Promise<FreestyleMarks> {
  return json(await fetch(`/api/jobs/${jobId}/freestyle${q(pair)}`))
}

/** Saves the marks and starts a re-score; poll getJob until it is done, then reload results. */
export async function putFreestyle(jobId: string, marks: FreestyleMarks, pair?: string | null): Promise<void> {
  await json(await fetch(`/api/jobs/${jobId}/freestyle${q(pair)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(marks),
  }))
}

export async function getCoaching(jobId: string, pair?: string | null): Promise<CoachingStatus> {
  return json(await fetch(`/api/jobs/${jobId}/coaching${q(pair)}`))
}

/** Starts generating coaching (reuses an up-to-date one unless force); poll getCoaching. */
export async function requestCoaching(jobId: string, force = false, pair?: string | null): Promise<void> {
  await json(await fetch(`/api/jobs/${jobId}/coaching${q(pair)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ force }),
  }))
}

/** Ask the coach about what the dancer is looking at (time = playhead in clip seconds). */
export async function askCoach(jobId: string, messages: ChatTurn[], time: number, moment: number | null,
  pair?: string | null): Promise<ChatReply> {
  return json(await fetch(`/api/jobs/${jobId}/chat${q(pair)}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages, time, moment }),
  }))
}
