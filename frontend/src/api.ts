// Thin client for the FastAPI backend (CONTRACT.md section 3).
import type { Annotation, Calibration, CoachingStatus, FreestyleMarks, JobStatus, PairAnnotations, Poses, Results } from './types'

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

export async function createJob(reference: File, comparison: File): Promise<string> {
  const body = new FormData()
  body.append('reference', reference)
  body.append('comparison', comparison)
  const res = await fetch('/api/jobs', { method: 'POST', body })
  return (await json<{ job_id: string }>(res)).job_id
}

export async function getJob(jobId: string): Promise<JobStatus> {
  return json(await fetch(`/api/jobs/${jobId}`))
}

export async function getResults(jobId: string): Promise<Results> {
  return json(await fetch(`/api/jobs/${jobId}/results`))
}

export function mediaUrl(jobId: string, kind: 'reference' | 'comparison' | 'debug'): string {
  return `/api/jobs/${jobId}/media/${kind}`
}

/** Keypoints for the pose views; null for jobs scored before poses.json existed. */
export async function getPoses(jobId: string): Promise<Poses | null> {
  const res = await fetch(`/api/jobs/${jobId}/poses`)
  if (res.status === 404) return null
  return json(res)
}

export async function getCalibration(): Promise<Calibration> {
  return json(await fetch('/api/calibration'))
}

export async function getAnnotations(jobId: string): Promise<PairAnnotations> {
  return json(await fetch(`/api/jobs/${jobId}/annotations`))
}

export async function putAnnotation(jobId: string, a: Annotation & { description: string }): Promise<PairAnnotations> {
  return json(await fetch(`/api/jobs/${jobId}/annotations`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(a),
  }))
}

export async function getFreestyle(jobId: string): Promise<FreestyleMarks> {
  return json(await fetch(`/api/jobs/${jobId}/freestyle`))
}

/** Saves the marks and starts a re-score; poll getJob until it is done, then reload results. */
export async function putFreestyle(jobId: string, marks: FreestyleMarks): Promise<void> {
  await json(await fetch(`/api/jobs/${jobId}/freestyle`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(marks),
  }))
}

export async function getCoaching(jobId: string): Promise<CoachingStatus> {
  return json(await fetch(`/api/jobs/${jobId}/coaching`))
}

/** Starts generating coaching (reuses an up-to-date one unless force); poll getCoaching. */
export async function requestCoaching(jobId: string, force = false): Promise<void> {
  await json(await fetch(`/api/jobs/${jobId}/coaching`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ force }),
  }))
}
