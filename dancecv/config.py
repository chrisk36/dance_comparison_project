"""All tunable parameters in one place. Values are recorded in results.json under "params"."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
CACHE_DIR = REPO_ROOT / "outputs" / "cache"

# Input limits, enforced by the aligner and the server and shown by the UI (GET /api/limits).
MIN_VIDEO_SECONDS = 3.0
MAX_VIDEO_SECONDS = 180.0
MAX_UPLOAD_MB = 150
MAX_DANCERS = 4  # people tracked per video when the uploader says there are several


@dataclass
class Params:
    # pose
    model: str = "full"  # "full" | "heavy"
    vis_threshold: float = 0.5  # joints below this visibility are treated as missing
    max_gap_frames: int = 5  # interpolate missing joints across gaps up to this long
    min_island_frames: int = 6  # drop isolated detections shorter than this (e.g. on end cards)

    # scoring
    theta_free_deg: float = 15.0  # limb angle error tolerated for free (keypoint noise, body proportions)
    theta_max_deg: float = 45.0  # limb angle error that scores 0
    motion_weighting: bool = True  # weight limbs by how much they move in the reference
    motion_full_deg: float = 45.0  # direction spread at which a limb gets full weight
    motion_floor: float = 0.25  # minimum weight factor for (near-)static limbs
    lag_window_s: float = 0.2  # comp may be this early/late without penalty
    mirror_margin: float = 3.0  # mirrored must beat original by this many points to be chosen
    lag_context_s: float = 0.5  # the lag must hold over a neighbourhood this long (local DTW-lite)
    min_valid_weight_frac: float = 0.5  # frame is scored only if this share of limb weight is visible

    # segments
    flag_threshold: float = 60.0  # smoothed frame score below this = out of sync
    # ...or one body part this far off for this long, even if the rest of the body is right
    # (one wrong arm alone rarely pulls the whole-body score under flag_threshold).
    part_flag_threshold: float = 35.0
    part_flag_min_s: float = 0.5
    # ...or a body shape (feet together vs apart, hands, facing; dancecv/shapes.py) clearly different
    # for this long. A shape scores 50 at about 10 deg more/less leg opening.
    shape_flag_threshold: float = 50.0
    shape_flag_min_s: float = 0.4
    good_score: float = 80.0  # scores at or above this read as "good" (the UI's green; uncalibrated band)
    smooth_s: float = 0.2
    min_segment_s: float = 0.3
    merge_gap_s: float = 0.2
    min_no_pose_s: float = 0.5

    # freestyle (see dancecv/freestyle.py)
    freestyle_auto: bool = True  # detect freestyle sections automatically
    freestyle_min_s: float = 2.0  # shorter low-match stretches are mistakes, not freestyle
    freestyle_merge_gap_s: float = 0.5
    freestyle_smooth_s: float = 1.0
    freestyle_shift_s: float = 2.0  # if any shift up to this (or mirroring) matches, it's not freestyle
    freestyle_min_motion: float = 0.5  # comp must move >= this x the reference's typical motion
    freestyle_context_min: float = 65.0  # rest of the clip must score >= this for auto-exclusion
    freestyle_max_frac: float = 0.35  # never auto-exclude more than this share of scored frames

    def to_dict(self) -> dict:
        return asdict(self)
