// Mirrors dancecv/contract.py and CONTRACT.md. Change all three together.

export type BodyPart = 'left_arm' | 'right_arm' | 'left_leg' | 'right_leg' | 'torso' | 'head'

export interface Alignment {
  reference_video: string
  comparison_video: string
  offset_seconds: number
  overlap_start_ref: number
  overlap_end_ref: number
  reference_fps: number
  comparison_fps: number
  alignment_confidence: number
  reference_trimmed?: string
  comparison_trimmed?: string
}

export type ReasonKind = 'limbs' | 'timing' | 'mirroring' | 'alignment_confidence' | 'pose_visibility' | 'freestyle'

/** One measured cause behind a score (dancecv/explain.py). */
export interface Reason {
  kind: ReasonKind
  severity: 'info' | 'minor' | 'major'
  title: string
  detail: string
  evidence: Record<string, unknown>
}

export interface LimbError {
  limb: string
  part: BodyPart
  mean_err_deg: number
  ref_direction?: string | null
  comp_direction?: string | null
}

export interface PartBreakdown {
  part: BodyPart
  mean_score: number | null
  weight_share: number
}

export interface Explanation {
  summary: string
  reasons: Reason[]
  parts: PartBreakdown[]
  limb_weights: Record<string, number>
  pct_frames_flagged: number | null
  pose_coverage: number
  median_lag_s: number | null
}

/** All primary times are trimmed-clip seconds (0 = overlap start). */
export interface Segment {
  start: number
  end: number
  start_ref_orig: number
  end_ref_orig: number
  start_comp_orig: number
  end_comp_orig: number
  severity: number
  severity_label: 'low' | 'medium' | 'high'
  mean_score: number
  worst_body_parts: BodyPart[]
  // Explanation; absent in results scored before explanations existed.
  reasons?: Reason[]
  limb_errors?: LimbError[]
  median_lag_s?: number | null
}

export interface Span {
  start: number
  end: number
}

export interface Results {
  schema_version: number
  alignment: Alignment
  media: { reference_trimmed: string; comparison_trimmed: string; debug_video?: string | null }
  fps: number
  overall_score: number | null
  mirrored: { global: boolean; segments: (Span & { mirrored: boolean })[] }
  segments: Segment[]
  no_pose_segments: Span[]
  frames: {
    t: number[]
    score: (number | null)[]
    lag_frames: (number | null)[]
    mirrored: boolean[]
    part_scores: Record<BodyPart, (number | null)[]>
    limb_angle_err_deg: Record<string, (number | null)[]>
    /** True where the frame is in an excluded freestyle section (score keeps the raw value). */
    freestyle?: boolean[]
  }
  params: Record<string, unknown> & { flag_threshold: number }
  explanation?: Explanation | null
  freestyle_segments?: FreestyleSpan[]
  /** The score if no freestyle section were left out; null when nothing is left out. */
  overall_score_with_freestyle?: number | null
}

/** A section where matching the reference isn't expected (dancecv/freestyle.py). */
export interface FreestyleSpan extends Span {
  source: 'auto' | 'user'
  /** true: left out of the score; false: suggestion only (still scored). */
  excluded: boolean
  mean_score: number | null
  note: string
  evidence: Record<string, unknown>
}

/** <job>/freestyle.json: a person's freestyle decisions. */
export interface FreestyleMarks {
  auto_detect: boolean
  marked: Span[]
  rejected_auto: Span[]
}

/** poses.json: cleaned keypoints of both trimmed clips (pixels, never mirrored). */
export interface PoseTrack {
  width: number
  height: number
  /** Per frame, flat [x0, y0, x1, y1, ...] in `joints` order; null where a joint is missing. */
  points: (number | null)[][]
}

export interface Poses {
  schema_version: number
  fps: number
  mirrored: boolean
  joints: string[]
  /** [limb name, from joint, to joint, body part]; "mid_hip"/"mid_shoulder" are virtual joints. */
  limbs: [string, string, string, BodyPart][]
  reference: PoseTrack
  comparison: PoseTrack
}

// ----- Calibration (dancecv/calibration.py) -----
export type RatingLabel = 'good' | 'similar' | 'different'

export interface Calibration {
  provisional: boolean
  provisional_reasons: string[]
  n_pairs: number
  n_human_pairs: number
  score_bands: { different_below: number; good_from: number }
  balanced_accuracy?: number | null
  spearman_score_vs_label?: number | null
  guidelines: Record<RatingLabel, string>
  labels: RatingLabel[]
}

export interface Moment {
  start: number
  end: number
}

export interface Annotation {
  annotator: string
  label: RatingLabel
  notes: string
  reviewed_full_video: boolean
  moments: Moment[]
  segment_feedback: (Moment & { verdict: 'correct' | 'false_alarm' })[]
  created?: string
}

export interface PairAnnotations {
  pair_id: string
  description: string
  annotations: Annotation[]
}

export type JobState = 'queued' | 'aligning' | 'pose' | 'scoring' | 'done' | 'error'

export interface JobStatus {
  job_id: string
  status: JobState
  progress: number
  error: string | null
}

// ----- Coaching (dancecv/facts.py, dancecv/coach.py) -----
export interface Fact {
  id: string
  kind: string
  moment: number | null
  text: string
  values: Record<string, unknown>
  importance: number
  caveat: boolean
}

export interface FactSheet {
  overall: Fact[]
  moments: { moment: number; start: number; end: number; mean_score: number; facts: Fact[] }[]
  mirrored: boolean
}

export interface Tip {
  text: string
  fact_ids: string[]
}

export interface MomentAdvice {
  moment: number
  headline: string
  tips: Tip[]
}

export interface Coaching {
  summary: string
  priorities: Tip[]
  moments: MomentAdvice[]
  source: 'claude' | 'rules' | 'claude+rules'
  model: string | null
  generated: string
  facts: FactSheet
  notes: string[]
  rejected: { where: string; text: string; reason: string }[]
}

export type CoachingStatus =
  | { status: 'none' | 'running' }
  | { status: 'error'; error: string }
  | { status: 'done'; coaching: Coaching; stale: boolean }
