"""alignment.json -> pose extraction -> normalisation/mirroring -> scoring -> explanation -> results.json
(+ poses.json with the keypoints for the side-by-side pose views)."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from dancecv import debug_viz
from dancecv.config import Params
from dancecv.contract import (
    BODY_PARTS, Alignment, DancerPair, DancerTrack, Dancers, Explanation, FreestyleMarks, Frames, Media, MirrorSpan, Mirroring, Results, Seed, Segment, Span, VideoDancers, dancers_in, load_alignment, pair_key,
)
from dancecv.explain import Explainer, SegmentExplanation, frames_flagged_pct
from dancecv import freestyle as fs_mod
from dancecv.normalize import JOINT_NAMES, clean
from dancecv.pose import torso_centre, extract_poses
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


def write_dancer_poses(path: Path, ref_pose, comp_pose, params: Params, fps: float) -> None:
    """dancer_poses.json: cleaned keypoints of every tracked dancer (not just the scored pair), so the
    video overlays can show everyone. Per video: picture size and per dancer the same per-frame points
    as poses.json."""
    import json
    T = min(len(ref_pose), len(comp_pose))

    def video(seq) -> dict:
        tracks = [_pose_track(clean(seq.kp[:T], params, person=p).pts, seq.width, seq.height)["points"]
                  for p in range(seq.kp.shape[1])]
        return {"width": seq.width, "height": seq.height, "tracks": tracks}

    path.write_text(json.dumps({"schema_version": 1, "fps": fps, "joints": JOINT_NAMES,
                                "limbs": [[name, a, b, part] for name, a, b, part, _ in LIMBS if name not in SHAPES],
                                "reference": video(ref_pose), "comparison": video(comp_pose)},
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


def default_pairs(n_ref: int, n_comp: int) -> list[tuple[int, int]]:
    """Who is scored against whom unless the user picks: one reference dancer is the model for every
    comparison dancer; with several on both sides, they pair up left to right."""
    if n_ref == 1:
        return [(0, c) for c in range(n_comp)]
    return [(i, i) for i in range(min(n_ref, n_comp))]


def pair_dir(out_dir: Path, primary: str, key: str) -> Path:
    """Where a pair's results live: the primary pair in the job directory, the others under pairs/."""
    return out_dir if key == primary else out_dir / "pairs" / key


def load_dancers(out_dir: Path) -> Optional[Dancers]:
    f = Path(out_dir) / "dancers.json"
    return Dancers.model_validate_json(f.read_text()) if f.exists() else None


def _video_dancers(seq, max_people: int, seeds: list[Seed]) -> VideoDancers:
    present = np.isfinite(seq.kp[:, :, [11, 12, 23, 24], 0]).any(axis=2)  # (T, P)
    tracks = []
    for p in range(seq.kp.shape[1]):
        centre = []
        for t in range(len(seq)):
            c = torso_centre(seq.kp[t, p]) if present[t, p] else None
            centre.append(None if c is None else [round(float(c[0]) / seq.width, 3), round(float(c[1]) / seq.height, 3)])
        tracks.append(DancerTrack(id=p, label=f"Dancer {p + 1}", presence=round(float(present[:, p].mean()), 3),
                                  centre=centre))
    return VideoDancers(max_people=max_people, dancers=tracks, seeds=seeds)


def run_from_alignment(alignment_path: str | Path, out_dir: str | Path | None = None,
                       params: Optional[Params] = None, debug: bool = True,
                       progress: Optional[Progress] = None,
                       freestyle: Optional[FreestyleMarks] = None,
                       reference_dancers: Optional[int] = None, comparison_dancers: Optional[int] = None,
                       pairs: Optional[list[tuple[int, int]]] = None,
                       reference_seeds: Optional[list[Seed]] = None,
                       comparison_seeds: Optional[list[Seed]] = None) -> Results:
    """Score the comparison video against the reference. Writes <out_dir>/results.json.

    freestyle: sections a person marked/rejected; default: <out_dir>/freestyle.json if present.
    reference_dancers / comparison_dancers: how many people to track in each video (default: what
        <out_dir>/dancers.json says, else 1).
    pairs: (reference dancer, comparison dancer) pairings to score (default: default_pairs). The
        first new pair in a fresh job is the primary one: its results.json is <out_dir>/results.json
        and the others are written to <out_dir>/pairs/<ref>-<comp>/. Returns the first pair's results.
    reference_seeds / comparison_seeds: clicks that pick the dancers of a video (dancer N = Nth click).
        None keeps what dancers.json has (clicks, or automatic tracking); [] goes back to automatic.
        New clicks, or a different dancer count, change who is who, so every earlier pairing is discarded
        (once tracking succeeded).
    """
    params = params or Params()
    alignment_path = Path(alignment_path)
    out_dir = Path(out_dir) if out_dir else alignment_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    report = progress or (lambda stage, frac: None)

    al = load_alignment(alignment_path)
    previous = load_dancers(out_dir)
    count_changed = previous is not None and bool(
        (reference_dancers and reference_dancers != previous.reference.max_people)
        or (comparison_dancers and comparison_dancers != previous.comparison.max_people))
    reseed = reference_seeds is not None or comparison_seeds is not None or count_changed
    ref_seeds = reference_seeds if reference_seeds is not None else (previous.reference.seeds if previous else [])
    comp_seeds = comparison_seeds if comparison_seeds is not None else (previous.comparison.seeds if previous else [])
    # The count the uploader chose stays the limit for clicking, however many dancers the clicks picked.
    n_ref = max(reference_dancers or (previous.reference.max_people if previous else 1), dancers_in(ref_seeds))
    n_comp = max(comparison_dancers or (previous.comparison.max_people if previous else 1), dancers_in(comp_seeds))

    # 1. Frame-locked trimmed clips (use the alignment step's if it made them).
    report("trim", 0.0)
    ref_clip, comp_clip = al.reference_trimmed, al.comparison_trimmed
    if not (ref_clip and comp_clip and Path(ref_clip).exists() and Path(comp_clip).exists()):
        export_clips(al.reference_video, al.comparison_video, out_dir, al.overlap_start_ref, al.overlap_end_ref,
                     al.offset_seconds, al.comparison_time_scale)
        ref_clip, comp_clip = str(out_dir / REFERENCE_CLIP), str(out_dir / COMPARISON_CLIP)

    # 2. Pose extraction (cached per file).
    ref_pose = extract_poses(ref_clip, params.model, progress=lambda f: report("pose", 0.5 * f), max_people=n_ref,
                          seeds=ref_seeds or None)
    comp_pose = extract_poses(comp_clip, params.model, progress=lambda f: report("pose", 0.5 + 0.5 * f),
                              max_people=n_comp, seeds=comp_seeds or None)

    fps = TARGET_FPS
    keep_pairs = previous is not None and not reseed
    dancers = Dancers(reference=_video_dancers(ref_pose, n_ref, ref_seeds),
                      comparison=_video_dancers(comp_pose, n_comp, comp_seeds),
                      primary=previous.primary if keep_pairs else "", pairs=list(previous.pairs) if keep_pairs else [])
    n_r, n_c = len(dancers.reference.dancers), len(dancers.comparison.dancers)
    todo = pairs if pairs is not None else default_pairs(n_r, n_c)
    for r, c in todo:
        if not (0 <= r < n_r and 0 <= c < n_c):
            raise ValueError(f"There is no dancer {r + 1} in the reference / dancer {c + 1} in the comparison video.")
    if not todo:
        raise ValueError("No dancers were found to compare.")
    if n_r > 1 or n_c > 1:
        write_dancer_poses(out_dir / "dancer_poses.json", ref_pose, comp_pose, params, fps)
    else:
        (out_dir / "dancer_poses.json").unlink(missing_ok=True)
    if reseed:  # who is who changed: pairings scored with the old dancers no longer mean anything
        shutil.rmtree(out_dir / "pairs", ignore_errors=True)
    if not dancers.primary:
        dancers.primary = pair_key(*todo[0])

    first: Optional[Results] = None
    for k, (r, c) in enumerate(todo):
        key = pair_key(r, c)
        target = pair_dir(out_dir, dancers.primary, key)
        target.mkdir(parents=True, exist_ok=True)
        lo, hi = k / len(todo), (k + 1) / len(todo)
        results = _score_pair(
            al, params, fps, ref_clip, comp_clip, ref_pose, comp_pose, r, c, target,
            freestyle if (freestyle is not None and key == dancers.primary) else load_freestyle_marks(target),
            debug and key == dancers.primary,
            lambda stage, frac, lo=lo, hi=hi: report(stage, lo + (hi - lo) * frac))
        dancers.pairs = [p for p in dancers.pairs if pair_key(p.reference, p.comparison) != key]
        dancers.pairs.append(DancerPair(reference=r, comparison=c, overall_score=results.overall_score))
        first = first or results
    dancers.pairs.sort(key=lambda p: (p.reference, p.comparison))
    tmp = out_dir / "dancers.json.tmp"
    tmp.write_text(dancers.model_dump_json())
    tmp.replace(out_dir / "dancers.json")
    report("done", 1.0)
    return first


def _score_pair(al: Alignment, params: Params, fps: float, ref_clip: str, comp_clip: str, ref_pose, comp_pose,
                r: int, c: int, out_dir: Path, marks: FreestyleMarks, debug: bool, report: Progress) -> Results:
    """Score reference dancer r against comparison dancer c; write results.json (+ poses.json) to out_dir."""
    # 3. Pair frames N <-> N; normalise; score both orientations.
    report("scoring", 0.0)
    T = min(len(ref_pose), len(comp_pose))
    ref_c = clean(ref_pose.kp[:T], params, person=r)
    comp_c = clean(comp_pose.kp[:T], params, person=c)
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
    return results
