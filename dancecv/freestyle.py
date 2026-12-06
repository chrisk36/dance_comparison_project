"""Freestyle sections: parts of a routine where matching the reference isn't expected.

Two sources:
  * user   - spans a person marked (FreestyleMarks.marked); always left out of the score.
  * auto   - detected here. From poses alone a freestyle break looks much like dancing the wrong
             moves, so a span is only *excluded* automatically when all of these hold:
               1. the whole-body match stays below the flag threshold for >= freestyle_min_s;
               2. no time shift within +-freestyle_shift_s or orientation makes it match: reaching the
                  flag threshold *and* gaining TIMING_GAIN points, the same test the explanations use
                  for "timing slip" (otherwise it is a timing / mirroring mistake, which stays scored);
               3. the dancer keeps moving (>= freestyle_min_motion x the reference's typical
                  limb speed) - standing still is a mistake, not freestyle;
               4. the rest of the clip follows the choreography (>= freestyle_context_min);
               5. auto spans cover <= freestyle_max_frac of the scored frames.
             4 and 5 look at the whole clip, user-marked sections included, so marking one section
             never flips the decision on another.
             Spans meeting 1-3 but failing 4 or 5 are reported as suggestions (still scored), and
             a person can reject any auto span (FreestyleMarks.rejected_auto).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from dancecv.config import Params
from dancecv.contract import FreestyleMarks, FreestyleSpan
from dancecv.explain import TIMING_GAIN
from dancecv.segments import merge_runs, nan_smooth, runs

ARM_LEG_LIMBS = slice(0, 8)  # LIMBS order: 4 arm limbs, then 4 leg limbs


@dataclass
class FreestyleResult:
    spans: list[FreestyleSpan]  # user + auto (excluded or suggested), sorted by start
    mask: np.ndarray  # (T,) True where frames are excluded from the score


def limb_speed(u: np.ndarray, fps: float) -> np.ndarray:
    """(T, L, 2) limb unit vectors -> (T,) mean angular speed of arm/leg limbs in deg/s."""
    u = u[:, ARM_LEG_LIMBS]
    cos = np.clip(np.sum(u[1:] * u[:-1], axis=2), -1.0, 1.0)
    deg = np.degrees(np.arccos(cos)) * fps  # (T-1, L)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN frames -> NaN
        speed = np.nanmean(deg, axis=1)
    return np.concatenate([[np.nan], speed])


def span_mask(spans, T: int, fps: float) -> np.ndarray:
    m = np.zeros(T, bool)
    for sp in spans:
        m[max(0, int(round(sp.start * fps))):min(T, int(round(sp.end * fps)))] = True
    return m


def _mean(x: np.ndarray) -> float | None:
    ok = np.isfinite(x)
    return round(float(x[ok].mean()), 1) if ok.any() else None


def detect(score: np.ndarray, wide: np.ndarray, wide_lags: np.ndarray, u_ref: np.ndarray, u_comp: np.ndarray,
           fps: float, params: Params, marks: FreestyleMarks | None = None) -> FreestyleResult:
    """score: (T,) raw frame scores (chosen orientation). wide: (2, K, T) frame scores at fixed lags
    `wide_lags` for both orientations (Explainer.wide). u_ref/u_comp: (T, L, 2) limb unit vectors."""
    marks = marks or FreestyleMarks()
    T = len(score)
    user_mask = span_mask(marks.marked, T, fps)
    spans = [FreestyleSpan(start=round(sp.start, 3), end=round(sp.end, 3), source="user", excluded=True,
                           mean_score=_mean(score[span_mask([sp], T, fps)]), note="Marked as freestyle.")
             for sp in marks.marked]

    if params.freestyle_auto and marks.auto_detect:
        spans += _auto(score, wide, wide_lags, u_ref, u_comp, fps, params, marks, user_mask)

    spans.sort(key=lambda sp: sp.start)
    mask = user_mask | span_mask([sp for sp in spans if sp.excluded], T, fps)
    return FreestyleResult(spans=spans, mask=mask)


def _auto(score, wide, wide_lags, u_ref, u_comp, fps, params: Params, marks: FreestyleMarks,
          user_mask: np.ndarray) -> list[FreestyleSpan]:
    T = len(score)
    thr = params.flag_threshold
    smooth = nan_smooth(score, max(1, int(round(params.freestyle_smooth_s * fps))))
    win = max(1, int(round(params.freestyle_smooth_s * fps)))
    ref_speed = nan_smooth(limb_speed(u_ref, fps), win)
    comp_speed = nan_smooth(limb_speed(u_comp, fps), win)
    typical = float(np.nanmedian(ref_speed)) if np.isfinite(ref_speed).any() else float("nan")
    moving = comp_speed >= params.freestyle_min_motion * typical if np.isfinite(typical) else np.zeros(T, bool)

    # 1 + 3: sustained whole-body low match while moving.
    cand = np.isfinite(smooth) & (smooth < thr) & moving & ~user_mask
    rs = merge_runs(runs(cand), int(round(params.freestyle_merge_gap_s * fps)))
    rs = [(a, b) for a, b in rs if b - a >= params.freestyle_min_s * fps]

    # 2: no shift / orientation explains it.
    lag_ok = np.abs(wide_lags) <= params.freestyle_shift_s * fps
    found = []
    for a, b in rs:
        best = -np.inf
        for o in range(wide.shape[0]):
            for k in np.flatnonzero(lag_ok):
                seg = wide[o, k, a:b]
                if np.isfinite(seg).mean() >= 0.5:
                    best = max(best, float(np.nanmean(seg)))
        current = float(np.nanmean(score[a:b]))
        if best >= thr and best - current >= TIMING_GAIN:
            continue  # matches at another timing/orientation: a mistake, not freestyle
        ratio = float(np.nanmean(comp_speed[a:b]) / typical) if typical > 0 else None
        found.append((int(a), int(b), None if not np.isfinite(best) else round(float(best), 1), ratio))
    if not found:
        return []

    # 4 + 5: the rest of the clip must follow the choreography; cap the excluded share.
    cand_mask = np.zeros(T, bool)
    for a, b, *_ in found:
        cand_mask[a:b] = True
    scored = np.isfinite(score)  # user marks deliberately included: see the module docstring
    rest = score[scored & ~cand_mask]
    context = float(rest.mean()) if len(rest) else float("nan")
    frac = float((cand_mask & scored).sum()) / max(1, int(scored.sum()))
    context_ok = np.isfinite(context) and context >= params.freestyle_context_min
    cap_ok = frac <= params.freestyle_max_frac

    out = []
    for a, b, best, ratio in found:
        dur = float(b - a) / fps
        mean = _mean(score[a:b])
        start, end = round(a / fps, 3), round(b / fps, 3)
        evidence = {"duration_s": round(dur, 2), "mean_score": mean, "best_aligned_score": best,
                    "motion_ratio": None if ratio is None else round(ratio, 2),
                    "context_score": None if not np.isfinite(context) else round(context, 1),
                    "auto_share": round(frac, 3)}
        base = (f"For {dur:.1f} s the whole body is off the reference (score {mean:.0f}) while you keep "
                f"moving, and no timing shift up to {params.freestyle_shift_s:.0f} s or mirroring makes it match.")
        if marks.overlaps_rejected(start, end):
            excluded, note = False, "Detected as freestyle, but you chose to keep scoring it."
        elif not context_ok:
            excluded = False
            note = (f"{base} It may be freestyle, but the rest of the performance scores {context:.1f} "
                    f"(below {params.freestyle_context_min:.0f}), so it is not left out automatically. "
                    f"Mark it as freestyle if it is.")
        elif not cap_ok:
            excluded = False
            note = (f"{base} It may be freestyle, but together the detected sections cover {frac:.0%} of the "
                    f"video (more than {params.freestyle_max_frac:.0%}), so none are left out automatically.")
        else:
            excluded, note = True, f"{base} Looks like freestyle, so it is left out of the score."
        out.append(FreestyleSpan(start=start, end=end, source="auto", excluded=excluded, mean_score=mean,
                                 note=note, evidence=evidence))
    return out
