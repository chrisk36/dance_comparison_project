"""Data contracts shared between alignment, scoring and the UI: the single definition of
alignment.json and results.json. frontend/src/types.ts mirrors these models for TypeScript
(tests/test_contract_mirror.py fails if the two drift apart).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------------------------------------------
# alignment.json  (output of dancecv.alignment.audio, input to pose/scoring)
# --------------------------------------------------------------------------------------
class Alignment(BaseModel):
    """Timing alignment of a comparison video against a reference video.

    Convention: comparison_time = reference_time * comparison_time_scale + offset_seconds
    (the scale is 1 unless the audio aligner corrected a playback-speed difference; then the
    trimmed clips are already speed-corrected and line up frame N <-> frame N).
    Video paths are absolute, or relative to the directory containing alignment.json.
    """

    model_config = ConfigDict(extra="allow")  # tolerate extra debug fields

    reference_video: str
    comparison_video: str
    offset_seconds: float
    overlap_start_ref: float
    overlap_end_ref: float
    reference_fps: float
    comparison_fps: float
    alignment_confidence: float = Field(ge=0.0, le=1.0)
    comparison_time_scale: float = Field(default=1.0, gt=0.0)
    warnings: list[str] = Field(default_factory=list)  # user-facing alignment caveats
    aligner: Optional[str] = None  # "audio" (matched) or "fixed-offset" (given offset)

    # Optional: clips cut to the overlap and re-encoded at 30 fps, so frame N == frame N.
    reference_trimmed: Optional[str] = None
    comparison_trimmed: Optional[str] = None

    @property
    def overlap_duration(self) -> float:
        return self.overlap_end_ref - self.overlap_start_ref

    def resolved(self, base_dir: Path) -> "Alignment":
        """Copy with every path made absolute relative to base_dir."""

        def fix(p: Optional[str]) -> Optional[str]:
            if p is None:
                return None
            pp = Path(p)
            return str(pp if pp.is_absolute() else (base_dir / pp).resolve())

        return self.model_copy(
            update={
                "reference_video": fix(self.reference_video),
                "comparison_video": fix(self.comparison_video),
                "reference_trimmed": fix(self.reference_trimmed),
                "comparison_trimmed": fix(self.comparison_trimmed),
            }
        )


def load_alignment(path: str | Path) -> Alignment:
    """Load alignment.json and resolve its paths to absolute paths."""
    path = Path(path)
    data = json.loads(path.read_text())
    return Alignment.model_validate(data).resolved(path.parent.resolve())


def save_alignment(alignment: Alignment, path: str | Path) -> None:
    Path(path).write_text(alignment.model_dump_json(indent=2, exclude_none=True))


# --------------------------------------------------------------------------------------
# results.json  (output of pose/scoring, input to the UI)
# All primary times are in trimmed-clip seconds (0 = overlap start).
# --------------------------------------------------------------------------------------
# The last three are body shapes (dancecv/shapes.py), scored like body parts.
BodyPart = Literal["left_arm", "right_arm", "left_leg", "right_leg", "torso", "head", "stance", "hands", "facing"]
BODY_PARTS: tuple[str, ...] = ("left_arm", "right_arm", "left_leg", "right_leg", "torso", "head", "stance", "hands",
                               "facing")


ReasonKind = Literal["limbs", "shape", "timing", "mirroring", "side_swap", "movement", "alignment_confidence",
                     "pose_visibility", "freestyle"]


class Reason(BaseModel):
    """One measured cause behind a score, phrased for the dancer, with the numbers behind it."""

    kind: ReasonKind
    severity: Literal["info", "minor", "major"]  # major = explains most of the lost points
    title: str  # short headline, e.g. "Running 0.4 s late"
    detail: str  # one or two sentences with the measured values
    evidence: dict = Field(default_factory=dict)  # machine-readable numbers behind the sentence


class LimbError(BaseModel):
    limb: str  # LIMB_NAMES entry, e.g. "l_forearm" (reference body's labels)
    part: BodyPart
    mean_err_deg: float  # mean angle error over the span
    ref_direction: Optional[str] = None  # e.g. "up-left" (screen directions, comp shown as scored)
    comp_direction: Optional[str] = None


class Segment(BaseModel):
    start: float  # trimmed-clip seconds
    end: float
    start_ref_orig: float  # seconds in the original reference video
    end_ref_orig: float
    start_comp_orig: float  # seconds in the original comparison video
    end_comp_orig: float
    severity: float  # 0..1, higher = worse
    severity_label: Literal["low", "medium", "high"]
    mean_score: float  # 0..100
    worst_body_parts: list[BodyPart]
    # Explanation (optional so older results.json files still load).
    reasons: list[Reason] = Field(default_factory=list)  # most important first
    limb_errors: list[LimbError] = Field(default_factory=list)  # worst first
    median_lag_s: Optional[float] = None  # tolerated lag inside the window (+ = comp late)


class Span(BaseModel):
    start: float
    end: float


class MirrorSpan(Span):
    mirrored: bool


class Mirroring(BaseModel):
    global_: bool = Field(alias="global")
    segments: list[MirrorSpan]

    model_config = ConfigDict(populate_by_name=True)


class FreestyleSpan(Span):
    """A section where matching the reference isn't expected (dancer improvises)."""

    source: Literal["auto", "user"]  # detected by dancecv.freestyle, or marked by a person
    excluded: bool  # True: left out of the score; False: only a suggestion (still scored)
    mean_score: Optional[float] = None  # what this span scored (before exclusion)
    note: str = ""  # why it was detected / why it is only a suggestion
    evidence: dict = Field(default_factory=dict)


class FreestyleMarks(BaseModel):
    """<job>/freestyle.json: a person's freestyle decisions, applied on (re)scoring."""

    auto_detect: bool = True
    marked: list[Span] = Field(default_factory=list)  # always excluded
    rejected_auto: list[Span] = Field(default_factory=list)  # auto detections to keep scoring

    def overlaps_rejected(self, start: float, end: float) -> bool:
        """True if >= half of [start, end) is covered by a rejected span."""
        cover = sum(max(0.0, min(end, r.end) - max(start, r.start)) for r in self.rejected_auto)
        return cover >= 0.5 * (end - start)


class DancerTrack(BaseModel):
    """One person followed through a clip (dancers are numbered left to right)."""

    id: int
    label: str  # "Dancer 1"
    presence: float  # share of frames the person was tracked, 0..1
    centre: list[Optional[list[float]]]  # per frame [x, y] of the torso, 0..1 of the picture; null if unseen


class Seed(BaseModel):
    """A click on one dancer at one moment: tracking starts from it and follows that person."""

    time: float = Field(ge=0)  # trimmed-clip seconds
    x: float = Field(ge=0, le=1)  # position in the picture, 0..1 (unmirrored)
    y: float = Field(ge=0, le=1)


SEED_MOMENT_S = 0.3  # clicks closer in time than this were made on the same frame


def dancers_in(seeds: list[Seed]) -> int:
    """How many dancers a list of clicks picks: the clicks made at the first moment. Clicking again at
    a later moment (to correct drift) repeats the same dancers in the same order."""
    return sum(1 for s in seeds if abs(s.time - seeds[0].time) <= SEED_MOMENT_S) if seeds else 0


class VideoDancers(BaseModel):
    max_people: int  # how many dancers the uploader said are in this video: the most that can be picked by clicking
    dancers: list[DancerTrack]
    # Clicks that picked the dancers (dancer N = Nth seed); empty = found automatically, left to right.
    seeds: list[Seed] = Field(default_factory=list)


class DancerPair(BaseModel):
    """A reference dancer matched with a comparison dancer, scored as its own results.json."""

    reference: int
    comparison: int
    overall_score: Optional[float] = None


class Dancers(BaseModel):
    """<job>/dancers.json: who is in each video and which pairings have been scored."""

    reference: VideoDancers
    comparison: VideoDancers
    primary: str  # pair key "<reference>-<comparison>" whose results.json sits in the job directory
    pairs: list[DancerPair]


def pair_key(reference: int, comparison: int) -> str:
    return f"{reference}-{comparison}"


class Media(BaseModel):
    reference_trimmed: str
    comparison_trimmed: str
    debug_video: Optional[str] = None


class Frames(BaseModel):
    t: list[float]  # trimmed-clip seconds, one entry per scored frame
    score: list[Optional[float]]  # 0..100, null where no valid pose
    lag_frames: list[Optional[int]]  # best comp lag within the tolerance window (+ = comp late)
    mirrored: list[bool]
    part_scores: dict[str, list[Optional[float]]]  # body part -> 0..100 per frame
    limb_angle_err_deg: dict[str, list[Optional[float]]]  # limb -> angle error per frame
    # True where the frame is inside an excluded freestyle span. score/part_scores keep the raw
    # values there (for display); they are left out of overall_score and segments.
    freestyle: list[bool] = Field(default_factory=list)


class PartBreakdown(BaseModel):
    part: BodyPart
    mean_score: Optional[float]  # 0..100 over all scored frames
    weight_share: float  # share of the frame score this part carries (motion weighting), 0..1


class Explanation(BaseModel):
    summary: str
    reasons: list[Reason]
    parts: list[PartBreakdown]
    limb_weights: dict[str, float]  # limb -> weight actually used (after motion weighting)
    pct_frames_flagged: Optional[float]
    pose_coverage: float  # share of frames with a scorable pose in both videos, 0..1
    median_lag_s: Optional[float]


class Results(BaseModel):
    schema_version: int = 1
    alignment: Alignment
    media: Media
    fps: float
    overall_score: Optional[float]  # 0..100, null if nothing could be scored
    mirrored: Mirroring
    segments: list[Segment]
    no_pose_segments: list[Span]
    frames: Frames
    params: dict
    explanation: Optional[Explanation] = None
    freestyle_segments: list[FreestyleSpan] = Field(default_factory=list)
    overall_score_with_freestyle: Optional[float] = None  # score if nothing were excluded
    # Whole-video time shift removed before scoring (+ = comparison late), and the score without removing it.
    global_shift_s: Optional[float] = None
    overall_score_as_recorded: Optional[float] = None

    def to_json(self) -> str:
        return self.model_dump_json(indent=2, by_alias=True)
