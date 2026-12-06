"""alignment.json -> pose extraction -> normalisation/mirroring -> scoring -> explanation -> results.json
(+ poses.json with the keypoints for the side-by-side pose views)."""
from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from dancecv import debug_viz
from dancecv.config import Params
from dancecv.contract import (
    BODY_PARTS, Alignment, Explanation, FreestyleMarks, Frames, Media, MirrorSpan, Mirroring, Results, Segment, Span, load_alignment,
)
from dancecv.explain import Explainer, SegmentExplanation, frames_flagged_pct
from dancecv import freestyle as fs_mod
from dancecv.normalize import JOINT_NAMES, clean
from dancecv.pose import extract_poses
from dancecv.scoring import LIMB_NAMES, LIMBS, SHAPES, MirrorDecision, ScoreSeries, score_with_mirroring
from dancecv.segments import RawSegment, find_no_pose, find_segments
from dancecv.alignment.audio import COMPARISON_CLIP, REFERENCE_CLIP, export_clips
from dancecv.video_io import TARGET_FPS

Progress = Callable[[str, float], None]


def _nan_to_none(x: np.ndarray, nd: int = 2) -> list:
    return [None if not np.isfinite(v) else round(float(v), nd) for v in x]


def _rel(path: str | Path, base: Path) -> str:
    try:
        return os.path.relpath(Path(path).resolve(), base.resolve())
    except ValueError:  # different drive (Windows)
        return str(Path(path).resolve())


def _pose_track(pts: np.ndarray, width: int, height: int) -> dict:
    """(T, J, 2) pixel coords -> {"width", "height", "points": per frame flat [x0, y0, x1, y1, ...]}."""
    return {"width": width, "height": height,
            "points": [[None if not np.isfinite(v) else round(float(v), 1) for v in f.reshape(-1)] for f in pts]}


def poses_dict(ref_pts: np.ndarray, comp_pts: np.ndarray, ref_size: tuple[int, int],
               comp_size: tuple[int, int], fps: float, mirrored: bool) -> dict:
    """The poses.json content: cleaned keypoints of both clips (unmirrored)."""
    T = min(len(ref_pts), len(comp_pts))
    return {"schema_version": 1, "fps": fps, "mirrored": mirrored, "joints": JOINT_NAMES,
            "limbs": [[name, a, b, part] for name, a, b, part, _ in LIMBS if name not in SHAPES],
            "reference": _pose_track(ref_pts[:T], *ref_size),
            "comparison": _pose_track(comp_pts[:T], *comp_size)}


def write_poses(path: Path, ref_pts: np.ndarray, comp_pts: np.ndarray, ref_size: tuple[int, int],
                comp_size: tuple[int, int], fps: float, mirrored: bool) -> None:
    """poses.json, for the side-by-side pose views and coaching facts."""
    import json
    path.write_text(json.dumps(poses_dict(ref_pts, comp_pts, ref_size, comp_size, fps, mirrored),
                               separators=(",", ":")))


def load_freestyle_marks(out_dir: Path) -> FreestyleMarks:
    f = Path(out_dir) / "freestyle.json"
    return FreestyleMarks.model_validate_json(f.read_text()) if f.exists() else FreestyleMarks()


@dataclass
class Analysis:
    decision: MirrorDecision
    series: ScoreSeries  # freestyle frames masked to NaN
    raw: dict  # unmasked score / lag / err / parts, for display
    freestyle: fs_mod.FreestyleResult
    segs: list[RawSegment]
    smooth: np.ndarray
    no_pose: list[tuple[int, int]]
    seg_expl: list[SegmentExplanation]
    explanation: Explanation
    overall: Optional[float]
    overall_with_freestyle: Optional[float]
    global_shift_s: Optional[float] = None
    overall_as_recorded: Optional[float] = None


def analyse(ref_pts: np.ndarray, comp_pts: np.ndarray, fps: float, params: Params,
            marks: Optional[FreestyleMarks] = None, alignment_confidence: float = 1.0) -> Analysis:
    """Cleaned keypoints of both clips -> scores, freestyle, segments and explanations."""
    marks = marks or FreestyleMarks()
    T = min(len(ref_pts), len(comp_pts))
    ref_pts, comp_pts = ref_pts[:T], comp_pts[:T]
    marked = fs_mod.span_mask(marks.marked, T, fps)
    decision = score_with_mirroring(ref_pts, comp_pts, fps, params, exclude=marked)
    ex = Explainer(ref_pts, comp_pts, decision, fps, params, alignment_confidence)
    # A whole-video time shift is one note, not a problem at every moment: score around it.
    as_recorded = decision.series.score
    shift = ex.global_shift()
    if shift is not None:
        decision = score_with_mirroring(ref_pts, comp_pts, fps, params, exclude=marked, center=shift)
        ex = Explainer(ref_pts, comp_pts, decision, fps, params, alignment_confidence)
    s = decision.series

    # Freestyle: find/apply sections that should not count, then mask them out of the series.
    fs = fs_mod.detect(s.score, ex.wide, ex.wide_lags - ex.center, ex.u_ref, ex.u_comp, fps, params, marks)
    raw = {"score": s.score.copy(), "lag": s.lag.copy(), "err": s.limb_err_deg.copy(),
           "parts": {p: v.copy() for p, v in s.part_scores.items()}}
    overall_with_fs = float(np.nanmean(raw["score"])) if np.isfinite(raw["score"]).any() else float("nan")
    if fs.mask.any():
        s.score[fs.mask] = np.nan
        s.lag[fs.mask] = np.nan
        s.limb_err_deg[fs.mask] = np.nan
        for v in s.part_scores.values():
            v[fs.mask] = np.nan
        ex.exclude(fs.mask)

    # Segments, and why each was flagged.
    segs, smooth = find_segments(s.score, s.part_scores, fps, params)
    no_pose = find_no_pose(raw["score"], fps, params)  # freestyle is not "no pose"
    seg_expl = [ex.segment(g) for g in segs]
    overall = s.mean()
    overall_r = round(overall, 1) if np.isfinite(overall) else None
    with_fs_r = round(overall_with_fs, 1) if fs.mask.any() and np.isfinite(overall_with_fs) else None
    recorded = None
    if shift is not None:
        kept = np.isfinite(as_recorded) & ~fs.mask
        recorded = round(float(np.mean(as_recorded[kept])), 1) if kept.any() else None
    explanation = ex.overall(seg_expl, frames_flagged_pct(s.score, segs), overall_r,
                             freestyle=fs.spans, score_with_freestyle=with_fs_r, score_as_recorded=recorded)
    return Analysis(decision, s, raw, fs, segs, smooth, no_pose, seg_expl, explanation, overall_r, with_fs_r,
                    None if shift is None else round(shift / fps, 3), recorded)


def build_results(a: Analysis, al: Alignment, media: Media, params: Params, fps: float) -> Results:
    """Assemble results.json from an analysis."""
    decision, segs, seg_expl, fs, raw = a.decision, a.segs, a.seg_expl, a.freestyle, a.raw
    T = len(raw["score"])
    t0_ref = al.overlap_start_ref
    def comp_orig(t_ref: float) -> float:  # reference time -> original comparison-video time
        return round(t_ref * al.comparison_time_scale + al.offset_seconds, 3)

    segments = [
        Segment(
            start=round(g.i0 / fps, 3), end=round(g.i1 / fps, 3),
            start_ref_orig=round(t0_ref + g.i0 / fps, 3), end_ref_orig=round(t0_ref + g.i1 / fps, 3),
            start_comp_orig=comp_orig(t0_ref + g.i0 / fps), end_comp_orig=comp_orig(t0_ref + g.i1 / fps),
            severity=round(g.severity, 3), severity_label=g.severity_label,
            mean_score=round(g.mean_score, 1), worst_body_parts=g.worst_body_parts,
            reasons=e.reasons, limb_errors=e.limb_errors, median_lag_s=e.median_lag_s,
        )
        for g, e in zip(segs, seg_expl)
    ]

    results = Results(
        alignment=al,
        media=media,
        fps=fps,
        overall_score=a.overall,
        global_shift_s=a.global_shift_s,
        overall_score_as_recorded=a.overall_as_recorded,
        mirrored=Mirroring(global_=decision.mirrored,
                           segments=[MirrorSpan(start=0.0, end=round(T / fps, 3), mirrored=decision.mirrored)]),
        segments=segments,
        no_pose_segments=[Span(start=round(i / fps, 3), end=round(j / fps, 3)) for i, j in a.no_pose],
        frames=Frames(
            t=[round(i / fps, 4) for i in range(T)],
            # Raw per-frame values (freestyle frames included, for display); see frames.freestyle.
            score=_nan_to_none(raw["score"]),
            lag_frames=[None if not np.isfinite(v) else int(v) for v in raw["lag"]],
            mirrored=[decision.mirrored] * T,
            part_scores={p: _nan_to_none(raw["parts"][p], 1) for p in BODY_PARTS},
            limb_angle_err_deg={n: _nan_to_none(raw["err"][:, k], 1) for k, n in enumerate(LIMB_NAMES)},
            freestyle=[bool(x) for x in fs.mask],
        ),
        params={**params.to_dict(),
                "mirror_mean_original": round(decision.mean_original, 2),
                "mirror_mean_mirrored": round(decision.mean_mirrored, 2)},
        explanation=a.explanation,
        freestyle_segments=fs.spans,
        overall_score_with_freestyle=a.overall_with_freestyle,
    )
    return results


def run_from_alignment(alignment_path: str | Path, out_dir: str | Path | None = None,
                       params: Optional[Params] = None, debug: bool = True,
                       progress: Optional[Progress] = None,
                       freestyle: Optional[FreestyleMarks] = None) -> Results:
    """Score the comparison video against the reference. Writes <out_dir>/results.json.

    freestyle: sections a person marked/rejected; default: <out_dir>/freestyle.json if present.
    """
    params = params or Params()
    alignment_path = Path(alignment_path)
    out_dir = Path(out_dir) if out_dir else alignment_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    report = progress or (lambda stage, frac: None)

    al = load_alignment(alignment_path)
    marks = freestyle if freestyle is not None else load_freestyle_marks(out_dir)

    # 1. Frame-locked trimmed clips (use the alignment step's if it made them).
    report("trim", 0.0)
    ref_clip, comp_clip = al.reference_trimmed, al.comparison_trimmed
    if not (ref_clip and comp_clip and Path(ref_clip).exists() and Path(comp_clip).exists()):
        export_clips(al.reference_video, al.comparison_video, out_dir, al.overlap_start_ref, al.overlap_end_ref,
                     al.offset_seconds, al.comparison_time_scale)
        ref_clip, comp_clip = str(out_dir / REFERENCE_CLIP), str(out_dir / COMPARISON_CLIP)

    # 2. Pose extraction (cached per file).
    ref_pose = extract_poses(ref_clip, params.model, progress=lambda f: report("pose", 0.5 * f))
    comp_pose = extract_poses(comp_clip, params.model, progress=lambda f: report("pose", 0.5 + 0.5 * f))

    # 3. Pair frames N <-> N; normalise; score both orientations.
    report("scoring", 0.0)
    fps = TARGET_FPS
    T = min(len(ref_pose), len(comp_pose))
    ref_c = clean(ref_pose.kp[:T], params)
    comp_c = clean(comp_pose.kp[:T], params)
    # 4. Score, freestyle, segments and explanations.
    a = analyse(ref_c.pts, comp_c.pts, fps, params, marks, al.alignment_confidence)
    decision, s, segs, smooth, no_pose = a.decision, a.series, a.segs, a.smooth, a.no_pose
    write_poses(out_dir / "poses.json", ref_c.pts, comp_c.pts, (ref_pose.width, ref_pose.height),
                (comp_pose.width, comp_pose.height), fps, decision.mirrored)

    # 5. Debug artifacts.
    media = Media(reference_trimmed=_rel(ref_clip, out_dir), comparison_trimmed=_rel(comp_clip, out_dir))
    if debug:
        report("debug", 0.0)
        debug_viz.render_debug_video(ref_clip, comp_clip, ref_c.pts, comp_c.pts, s.score, s.lag, segs,
                                     decision.mirrored, fps, out_dir / "debug.mp4")
        media.debug_video = "debug.mp4"
        overall_txt = f"{np.nanmean(s.score):.1f}" if np.isfinite(s.score).any() else "n/a"
        debug_viz.render_timeline(
            s.score, smooth, segs, no_pose, fps, params.flag_threshold,
            f"{Path(al.reference_video).name} vs {Path(al.comparison_video).name}: overall {overall_txt}"
            f"{'  (comp mirrored)' if decision.mirrored else ''}",
            out_dir / "timeline.png")
        debug_viz.render_flagged_strip(ref_clip, comp_clip, ref_c.pts, comp_c.pts, s.score, segs, fps,
                                       out_dir / "flagged_strip.png")

    results = build_results(a, al, media, params, fps)
    tmp = out_dir / "results.json.tmp"  # atomic: the UI may read while a re-score writes
    tmp.write_text(results.to_json())
    tmp.replace(out_dir / "results.json")
    report("done", 1.0)
    return results
