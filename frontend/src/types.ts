// Mirrors the Python models (dancecv/contract.py and friends); tests/test_contract_mirror.py checks they match.

/** contract.BODY_PARTS, in display order. */
export const BODY_PARTS = ['left_arm', 'right_arm', 'left_leg', 'right_leg', 'torso', 'head', 'stance', 'hands', 'facing'] as const
export type BodyPart = (typeof BODY_PARTS)[number]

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
  /** comparison_time = reference_time * scale + offset; 1 unless playback speed was corrected. */
  comparison_time_scale?: number
  /** User-facing caveats from the audio aligner (speed corrected, low confidence). */
  warnings?: string[]
  /** 'audio' when matched from the soundtracks, 'fixed-offset' when an offset was given. */
  aligner?: string | null
}

export type ReasonKind = 'limbs' | 'shape' | 'timing' | 'mirroring' | 'side_swap' | 'movement' | 'alignment_confidence' | 'pose_visibility' | 'freestyle'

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
  /** dancecv.config.Params as scored (the server fills params added since from today's defaults). */
  params: Record<string, unknown> & {
    flag_threshold: number
    good_score: number
    theta_free_deg: number
    theta_max_deg: number
    smooth_s: number
  }
  explanation?: Explanation | null
  freestyle_segments?: FreestyleSpan[]
  /** The score if no freestyle section were left out; null when nothing is left out. */
  overall_score_with_freestyle?: number | null
  /** Whole-video time shift removed before scoring (+ = comparison late), and the score without removing it. */
  global_shift_s?: number | null
  overall_score_as_recorded?: number | null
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

export type JobState = 'queued' | 'downloading' | 'aligning' | 'pose' | 'scoring' | 'done' | 'error'

/** GET /api/limits (dancecv/config.py). */
export interface Limits {
  max_dancers: number
  max_upload_mb: number
  min_video_seconds: number
  max_video_seconds: number
}

export interface JobStatus {
  job_id: string
  status: JobState
  progress: number
  /** What is happening right now, in words ("Tracking your dance"). */
  detail: string | null
  error: string | null
  updated: number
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
  facts_hash: string
}

/** One message in the coach chat (dancecv.coach.ChatTurn). */
export interface ChatTurn {
  role: 'user' | 'assistant'
  text: string
}

/** The coach's answer (dancecv.coach.ChatReply). */
export interface ChatReply {
  text: string
  fact_ids: string[]
  source: 'claude' | 'rules'
  model: string | null
  /** The flagged moment the answer is about (1-based), if any. */
  moment: number | null
  notes: string[]
}

export type CoachingStatus =
  | { status: 'none' | 'running' }
  | { status: 'error'; error: string }
  | { status: 'done'; coaching: Coaching; stale: boolean }

// ----- Several dancers (dancecv/contract.py) -----
/** dancer_poses.json: every tracked dancer's keypoints (same layout as a PoseTrack, per dancer). */
export interface DancerPoses {
  reference: { width: number; height: number; tracks: (number | null)[][][] }
  comparison: { width: number; height: number; tracks: (number | null)[][][] }
}

export interface DancerTrack {
  id: number
  label: string
  presence: number
  /** Per frame [x, y] of the torso as a 0..1 share of the picture; null where the dancer isn't seen. */
  centre: ([number, number] | null)[]
}

/** A click on one dancer at one moment (picture position 0..1, unmirrored; time in clip seconds). */
export interface Seed {
  time: number
  x: number
  y: number
}

export interface VideoDancers {
  max_people: number
  dancers: DancerTrack[]
  /** Clicks that picked the dancers (dancer N = Nth click); empty = found automatically. */
  seeds: Seed[]
}

export interface DancerPair {
  reference: number
  comparison: number
  overall_score: number | null
}

export interface Dancers {
  reference: VideoDancers
  comparison: VideoDancers
  /** Pair key "<reference>-<comparison>" (0-based) whose results are the default. */
  primary: string
  pairs: DancerPair[]
}
