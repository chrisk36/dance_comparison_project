"""Explain why a score was assigned: measured causes for the overall score and each flagged segment.

Every reason is backed by a number computed from the same pose data the score uses:

  limbs                 which limbs differ, by how many degrees, and in which screen direction
  shape                 how body parts sit relative to each other: feet together vs apart, hands
                        together vs apart, facing the camera vs turned (dancecv/shapes.py)
  timing                tolerated lag inside the window, or a better match at a larger shift
                        (= the move is right but early/late, rather than a wrong move)
  mirroring             the chosen orientation, and sections that match the other orientation better
  side_swap             arms or legs swapped: the move matches with the other side's limbs
  movement              the dancer barely moves (or moves far more) where the reference moves
  pose_visibility       share of frames in which the limbs were actually tracked
  alignment_confidence  confidence of the audio alignment the frame pairing relies on

A flagged moment lists every problem found, not just the biggest: body positions are measured at the
timing that matches best, so "early AND wrong arm angle" shows up as two problems. Whole-video
findings (a constant time shift, low alignment confidence) are notes on the overall explanation,
never repeated per moment; the constant shift is removed before scoring (see global_shift).
"""
from __future__ import annotations

from dataclasses import dataclass

import re

import numpy as np

from dancecv.config import Params
from dancecv.contract import BODY_PARTS, Explanation, FreestyleSpan, LimbError, PartBreakdown, Reason
from dancecv.normalize import mirror
from dancecv.scoring import LIMB_NAMES, LIMB_PART, LIMB_WEIGHTS, SHAPES, MirrorDecision, limb_units, score_at_lag
from dancecv.shapes import SHAPES as SHAPE_SPECS, Shape
from dancecv.segments import RawSegment

# Search range for "would this match at a larger shift?" (beyond the tolerated lag window).
WIDE_LAG_S = 2.0
# Points a shifted / other-orientation match must gain to count as the cause.
TIMING_GAIN = 12.0
GLOBAL_OFFSET_GAIN = 8.0
MIRROR_GAIN = 10.0
# Visibility (share of limb-frames tracked) and audio-alignment confidence cut-offs.
VIS_MINOR, VIS_MAJOR = 0.7, 0.4
CONF_MINOR, CONF_MAJOR = 0.6, 0.35
# Only arm/leg limbs get a direction word; lines (shoulders/hips/torso/head) read badly as directions.
DIRECTIONAL = {"l_upper_arm", "l_forearm", "r_upper_arm", "r_forearm", "l_thigh", "l_shin", "r_thigh", "r_shin"}
_SEVERITY_RANK = {"major": 0, "minor": 1, "info": 2}
# Side swaps: limb pairs, and how much better (degrees) the swapped match must be.
PAIRS = {"arm": (("l_upper_arm", "l_forearm"), ("r_upper_arm", "r_forearm")),
         "leg": (("l_thigh", "l_shin"), ("r_thigh", "r_shin"))}
SWAP_GAIN_DEG = 20.0
# A timing slip must explain the moment by this many degrees (mean limb error) better than the
# explanations that keep the timing (side swaps). Choreography repeats, so some shifted moment
# often resembles a wrong move; the timing explanation has to clearly win.
TIMING_BEATS_DEG = 8.0
# Movement: a limb group moving below/above these shares of the reference's angular speed.
MOVE_GROUPS = {"arms": ("l_upper_arm", "l_forearm", "r_upper_arm", "r_forearm"),
               "legs": ("l_thigh", "l_shin", "r_thigh", "r_shin")}
MIN_REF_MOTION_DEG_S = 60.0
TOO_LITTLE, TOO_MUCH = 0.35, 2.5


def shape_display(shape: Shape, v: float) -> float:
    """A shape value as shown to the dancer: whole degrees, torso lengths to 0.01, or whole percent."""
    return round(v) if shape.unit == "deg" else round(v, 2) if shape.unit == "torso" else round(100 * v)


def limb_label(limb: str) -> str:
    """'l_forearm' -> 'left forearm', 'shoulder_line' -> 'shoulder line'."""
    side = {"l": "left ", "r": "right "}.get(limb.split("_", 1)[0], "")
    rest = limb.split("_", 1)[1] if side else limb
    return side + rest.replace("_", " ")


def part_label(part: str) -> str:
    return part.replace("_", " ")


def direction_word(v: np.ndarray) -> str | None:
    """Screen direction of a 2-D image-space vector (y down), or None if undefined."""
    if not np.all(np.isfinite(v)) or np.linalg.norm(v) < 1e-9:
        return None
    ang = np.degrees(np.arctan2(-v[1], v[0])) % 360  # 0 = right, 90 = up
    words = ["right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"]
    return words[int(((ang + 22.5) % 360) // 45)]


def _mean_dir(u: np.ndarray) -> np.ndarray | None:
    """Circular mean of (n, 2) unit vectors; None if they disagree too much to summarise."""
    ok = np.all(np.isfinite(u), axis=1)
    if ok.sum() == 0:
        return None
    m = u[ok].mean(axis=0)
    return m if np.linalg.norm(m) >= 0.5 else None  # resultant length < 0.5: limb swings around


def _nanmean(x: np.ndarray, min_frac: float = 0.0) -> float:
    ok = np.isfinite(x)
    if ok.sum() == 0 or ok.mean() < min_frac:
        return float("nan")
    return float(np.mean(x[ok]))


def swap_sides(text: str) -> str:
    """'left forearm' <-> 'right forearm' (whole words only)."""
    return re.sub(r"\b(left|right)\b", lambda m: "right" if m.group(1) == "left" else "left", text)


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _angle_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Angle between (..., 2) unit vectors, degrees (NaN propagates)."""
    return np.degrees(np.arccos(np.clip(np.sum(u * v, axis=-1), -1.0, 1.0)))


def _flip(u: np.ndarray) -> np.ndarray:
    """Mirror screen directions left-right."""
    return u * np.array([-1.0, 1.0])


def _sorted(reasons: list[Reason]) -> list[Reason]:
    return sorted(reasons, key=lambda r: _SEVERITY_RANK[r.severity])


@dataclass
class SegmentExplanation:
    reasons: list[Reason]
    limb_errors: list[LimbError]
    median_lag_s: float | None


class Explainer:
    """Precomputes the shared signals once, then explains each segment and the whole clip."""

    def __init__(self, ref_pts: np.ndarray, comp_pts: np.ndarray, decision: MirrorDecision, fps: float,
                 params: Params, alignment_confidence: float):
        self.fps, self.params, self.decision = fps, params, decision
        self.series = decision.series
        self.alignment_confidence = alignment_confidence
        T = len(self.series.score)
        comp_used = mirror(comp_pts[:T]) if decision.mirrored else comp_pts[:T]
        self.u_ref = limb_units(ref_pts[:T])
        self.u_comp = limb_units(comp_used)
        self.T = T
        self.window = int(round(params.lag_window_s * fps))
        self.center = decision.center  # whole-video shift (frames) the scores were measured around
        # Frame scores at every fixed lag in +-WIDE_LAG_S, for both orientations: (2, K, T).
        # Index 0 = chosen orientation, 1 = the other one (a large time shift can make the mirror
        # decision, which only searches the small lag window, pick the wrong orientation).
        W = max(self.window + 1, int(round(WIDE_LAG_S * fps)))
        self.wide_lags = self.center + np.arange(-W, W + 1)
        u_other = limb_units(comp_pts[:T] if decision.mirrored else mirror(comp_pts[:T]))
        self.u_other = u_other
        # Body-shape values per frame (symmetric, so the scored orientation doesn't matter).
        self.shape_ref = {n: sh.measure(ref_pts[:T]) for n, sh in SHAPE_SPECS.items()}
        self.shape_comp = {n: sh.measure(comp_used) for n, sh in SHAPE_SPECS.items()}
        self.wide = np.stack([
            np.stack([score_at_lag(self.u_ref, u, int(k), self.series.limb_weights, params)[0]
                      for k in self.wide_lags])
            for u in (self.u_comp, u_other)])
        self.excluded = np.zeros(T, bool)

    def exclude(self, mask: np.ndarray) -> None:
        """Leave frames (freestyle) out of every later explanation. The series must be masked too."""
        self.excluded = mask[:self.T].copy()
        self.wide[:, :, self.excluded] = np.nan

    def _own(self, label: str) -> str:
        """Body-part label (reference sides) -> the dancer's own part it was matched with.

        Explanation text talks to the dancer, so when the performance was scored mirrored the
        reference's left arm is called "right arm" (the dancer's limb). Evidence keys keep the
        reference names, which is what the per-frame data and the UI tables are labelled with.
        """
        return swap_sides(label) if self.decision.mirrored else label

    def _best_shift(self, a: int, b: int, min_frac: float) -> tuple[float, int, bool] | None:
        """Best mean score over frames [a, b) at a fixed lag outside the tolerance window.

        Returns (score, lag in frames, True if in the other orientation), or None.
        """
        outside = np.abs(self.wide_lags - self.center) > self.window
        best = None
        for o in (0, 1):
            for i in np.flatnonzero(outside):
                m = _nanmean(self.wide[o, i, a:b], min_frac=min_frac)
                # The other orientation must win clearly, not by noise.
                if np.isfinite(m) and (best is None or m > best[0] + (MIRROR_GAIN / 2 if o else 0)):
                    best = (m, int(self.wide_lags[i]), bool(o))
        return best

    def _orientation_note(self, other: bool) -> str:
        if not other:
            return ""
        return " and un-mirrored" if self.decision.mirrored else " and mirrored"

    def global_shift(self) -> int | None:
        """A constant shift (frames) under which the whole clip matches clearly better, or None.

        Measured on uncentred scores. A shift like this is usually the recording (audio and video out
        of sync, or a delayed start) or the dancer being early/late throughout: one fix, not a
        problem at every moment, so the pipeline re-scores around it and reports it once.
        """
        cur = self.series.mean()
        found = self._best_shift(0, self.T, min_frac=0.5)
        if not (found and np.isfinite(cur) and found[0] - cur >= GLOBAL_OFFSET_GAIN):
            return None
        # Neighbouring shifts often score almost the same (a held pose matches at several lags):
        # take the middle of the near-best run around the winner rather than its first frame.
        best, k, other = found
        o = int(other)
        means = np.array([_nanmean(self.wide[o, i], min_frac=0.5) for i in range(len(self.wide_lags))])
        i = int(np.flatnonzero(self.wide_lags == k)[0])
        near = np.nan_to_num(means, nan=-1.0) >= best - 0.5
        lo = hi = i
        while lo > 0 and near[lo - 1]:
            lo -= 1
        while hi < len(near) - 1 and near[hi + 1]:
            hi += 1
        return int(self.wide_lags[(lo + hi) // 2])

    # ----------------------------------------------------------------------------------- segments
    def segment(self, seg: RawSegment) -> SegmentExplanation:
        """Every problem in a flagged moment, most important first."""
        a, b = seg.i0, seg.i1
        p = self.params
        reasons: list[Reason] = []

        # Timing, relative to the whole-video shift: tolerated lag, or a better match further away.
        lags = self.series.lag[a:b]
        lags = lags[np.isfinite(lags)] - self.center
        median_lag_s = round(float(np.median(lags)) / self.fps, 3) if len(lags) else None
        timing = self._shifted_match(a, b, seg.mean_score)
        if timing:
            shifted = np.full(b - a, float(timing.evidence["lag_frames"]))
            u_t = self.u_other if timing.evidence["other_orientation"] else self.u_comp
            keep_timing = [self._residual_err(a, b, self.series.lag[a:b], self.u_comp)]  # as danced (or swapped)
            if self.decision.other is not None:  # or the whole section the other way round
                keep_timing.append(self._residual_err(a, b, self.decision.other.lag[a:b], self.u_other))
            if not self._residual_err(a, b, shifted, u_t) < np.nanmin(keep_timing + [np.inf]) - TIMING_BEATS_DEG:
                timing = None
        if timing:
            reasons.append(timing)
        elif median_lag_s is not None and abs(median_lag_s) * self.fps >= 2:
            reasons.append(self._tolerated_lag(median_lag_s))

        # A timing slip in the chosen orientation explains why the other one looked better here.
        mirroring = None if timing and not timing.evidence["other_orientation"] else self._other_orientation(a, b)

        # Body positions at the timing that matches best: if the dancer is early or late here, compare
        # the move they danced with the move it should have been, so a wrong angle on top of a timing
        # slip is still found (instead of reporting the differences between two different moves).
        if timing and not timing.evidence["other_orientation"]:
            lag = np.full(b - a, float(timing.evidence["lag_frames"]))
        else:
            lag = self.series.lag[a:b]
        limb_errors = self._limb_errors(a, b, lag)

        explained: set[str] = set()
        swaps = self._side_swaps(a, b, lag)
        if len(swaps) == len(PAIRS) and not mirroring:
            # Arms and legs both on the wrong side: the whole section is mirrored.
            mirroring = self._mirrored_section(swaps)
        if mirroring:  # a mirrored section explains every side-dependent difference
            reasons.append(mirroring)
        else:
            for swap in swaps:
                reasons.append(swap)
                explained.update(swap.evidence["limbs"])
            limb_reason = self._limb_reason([le for le in limb_errors if le.limb not in explained],
                                            residual=timing.evidence["score_if_shifted"] if timing else None)
            if limb_reason:
                reasons.append(limb_reason)
        reasons += self._shapes(a, b, lag)
        if not mirroring:
            reasons += self._movement(a, b, lag)

        vis = self._visibility(a, b)
        if vis:
            reasons.append(vis)
        if not [r for r in reasons if r.severity != "info" and r.kind != "pose_visibility"]:
            reasons.append(Reason(kind="limbs", severity="minor", title="Small differences across the body",
                                  detail=f"No single limb stands out; the pose differs slightly everywhere "
                                         f"(mean score {seg.mean_score:.0f}, flagged below {p.flag_threshold:.0f}).",
                                  evidence={"mean_score": round(seg.mean_score, 1)}))
        return SegmentExplanation(_sorted(reasons), limb_errors, median_lag_s)

    def _shifted_match(self, a: int, b: int, current: float) -> Reason | None:
        """Does the segment match much better at a lag beyond the tolerance window?"""
        found = self._best_shift(a, b, min_frac=0.6)
        if not found:
            return None
        best, k, other = found
        # The timing fix must win clearly. It need not make the moment good: whatever is still off
        # at the right timing is reported as its own problem.
        if best - current < TIMING_GAIN:
            return None
        s = (k - self.center) / self.fps
        when = "late" if k > 0 else "early"
        return Reason(
            kind="timing", severity="major", title=f"Running {abs(s):.2f} s {when}",
            detail=f"Your moves here match the reference better if shifted {abs(s):.2f} s"
                   f"{self._orientation_note(other)} (score {best:.0f} instead of {current:.0f}). That is outside the "
                   f"±{self.params.lag_window_s:.1f} s tolerance"
                   f"{' around the whole-video shift' if self.center else ''}.",
            evidence={"shift_s": round(s, 3), "score_if_shifted": round(best, 1), "score": round(current, 1),
                      "tolerance_s": self.params.lag_window_s, "other_orientation": other, "lag_frames": int(k)})

    def _tolerated_lag(self, lag_s: float, where: str = "here") -> Reason:
        when = "late" if lag_s > 0 else "early"
        tol = self.params.lag_window_s
        at_edge = abs(lag_s) >= tol - 0.5 / self.fps
        if at_edge:
            return Reason(kind="timing", severity="minor", title=f"At the edge of the timing tolerance ({when})",
                          detail=f"The best match {where} is {abs(lag_s):.2f} s {when}, the most the ±{tol:.1f} s "
                                 f"tolerance allows, so you may be even {'later' if lag_s > 0 else 'earlier'} than that. Points lost here "
                                 f"are partly timing.",
                          evidence={"lag_s": lag_s, "tolerance_s": tol, "at_edge": True})
        return Reason(kind="timing", severity="info", title=f"Slightly {when} ({abs(lag_s):.2f} s), not penalised",
                      detail=f"You were about {abs(lag_s):.2f} s {when} {where}. That is inside the "
                             f"±{tol:.1f} s tolerance, so it did not cost points.",
                      evidence={"lag_s": lag_s, "tolerance_s": tol, "at_edge": False})

    def _other_orientation(self, a: int, b: int) -> Reason | None:
        other = self.decision.other
        if other is None:
            return None
        chosen_s, other_s = self.series.score[a:b], other.score[a:b]
        both = np.isfinite(chosen_s) & np.isfinite(other_s)
        if both.sum() < max(3, 0.5 * (b - a)):
            return None
        c, o = float(chosen_s[both].mean()), float(other_s[both].mean())
        if o - c < MIRROR_GAIN:
            return None
        # A mirrored section mirrors the whole body. If arms or legs fit clearly worse mirrored, only
        # some limbs are on the wrong side: that is a side swap (or a wrong move), not mirroring.
        for names in MOVE_GROUPS.values():
            cols = [LIMB_NAMES.index(n) for n in names]
            e_c = _nanmean(_angle_deg(*self._matched(a, b, self.u_comp, self.series.lag[a:b], cols)))
            e_o = _nanmean(_angle_deg(*self._matched(a, b, self.u_other, other.lag[a:b], cols)))
            if np.isfinite(e_c) and np.isfinite(e_o) and e_o > e_c + 10:
                return None
        if self.decision.mirrored:
            title, what = "Not mirrored in this section", "un-mirrored (same sides as the reference)"
        else:
            title, what = "Mirrored in this section", "as a mirror image"
        return Reason(kind="mirroring", severity="major", title=title,
                      detail=f"This section matches better {what}: {o:.0f} vs {c:.0f}. You may have switched "
                             f"sides here; the rest of the video was scored "
                             f"{'mirrored' if self.decision.mirrored else 'un-mirrored'}.",
                      evidence={"score_other_orientation": round(o, 1), "score": round(c, 1),
                                "global_mirrored": self.decision.mirrored})

    def _pairs(self, a: int, b: int, lag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Reference frames in [a, b) and the comparison frames they are matched with at `lag`."""
        t = np.arange(a, b)
        ok = np.isfinite(lag)
        return t[ok], np.clip(t[ok] + lag[ok].astype(int), 0, self.T - 1)

    def _matched(self, a: int, b: int, u_comp: np.ndarray, lag: np.ndarray,
                 cols: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Reference and comparison limb directions (columns `cols`) for the frames matched at `lag`."""
        t_ref, t_comp = self._pairs(a, b, lag)
        return self.u_ref[t_ref][:, cols], u_comp[t_comp][:, cols]

    def _limb_errors(self, a: int, b: int, lag: np.ndarray) -> list[LimbError]:
        t_ref, t_comp = self._pairs(a, b, lag)
        err = _angle_deg(self.u_ref[t_ref], self.u_comp[t_comp])
        err[self.excluded[t_ref]] = np.nan
        out = []
        for k, name in enumerate(LIMB_NAMES):
            if name in SHAPES:  # reported in their own units by _stance
                continue
            e = _nanmean(err[:, k], min_frac=0.5) if len(err) else float("nan")
            if not np.isfinite(e):
                continue
            ref_dir = comp_dir = None
            if name in DIRECTIONAL:
                mr, mc = _mean_dir(self.u_ref[t_ref, k]), _mean_dir(self.u_comp[t_comp, k])
                ref_dir = direction_word(mr) if mr is not None else None
                comp_dir = direction_word(mc) if mc is not None else None
            out.append(LimbError(limb=name, part=LIMB_PART[k], mean_err_deg=round(e, 1),
                                 ref_direction=ref_dir, comp_direction=comp_dir))
        # Rank by error weighted by how much the limb counts toward the score.
        w = dict(zip(LIMB_NAMES, self.series.limb_weights / LIMB_WEIGHTS))
        return sorted(out, key=lambda le: -le.mean_err_deg * (0.5 + 0.5 * w[le.limb]))

    def _limb_reason(self, limb_errors: list[LimbError], residual: float | None) -> Reason | None:
        """Limbs still off (at the best timing). residual: the moment's score at that timing, if shifted."""
        bad = [le for le in limb_errors if le.mean_err_deg > self.params.theta_free_deg + 10][:3]
        if not bad:
            return None
        parts = list(dict.fromkeys(self._own(part_label(le.part)) for le in bad))
        title = (f"{parts[0].capitalize()} position differs" if len(parts) == 1
                 else f"{parts[0].capitalize()} and {parts[1]} positions differ")
        bits = []
        for le in bad:
            s = f"{self._own(limb_label(le.limb))} off by {le.mean_err_deg:.0f}°"
            if le.ref_direction and le.comp_direction and le.ref_direction != le.comp_direction:
                s += f" (on screen the reference's points {le.ref_direction}, yours {le.comp_direction})"
            bits.append(s)
        # Major if the limb is far off, or the moment is still low at the right timing.
        still_low = residual is None or residual < self.params.flag_threshold
        far_off = bad[0].mean_err_deg >= self.params.theta_max_deg
        when = "Even at the right timing: " if residual is not None else ""
        return Reason(kind="limbs", severity="major" if still_low or far_off else "minor",
                      title=title, detail=when + ("; ".join(bits) if when else _cap("; ".join(bits))) + ".",
                      evidence={le.limb: le.mean_err_deg for le in bad})

    def _mirrored_section(self, swaps: list[Reason]) -> Reason:
        e = max(sw.evidence["err_deg"] for sw in swaps)
        e_sw = max(sw.evidence["err_swapped_deg"] for sw in swaps)
        title = "Not mirrored in this section" if self.decision.mirrored else "Mirrored in this section"
        return Reason(kind="mirroring", severity="major", title=title,
                      detail=f"Both your arms and legs are on the opposite sides here: they match within {e_sw:.0f}° "
                             f"the other way round, against {e:.0f}° as danced. You may have switched sides.",
                      evidence={"err_deg": e, "err_swapped_deg": e_sw, "global_mirrored": self.decision.mirrored})

    def _pair_errors(self, a: int, b: int, lag: np.ndarray,
                     u_comp: np.ndarray | None = None) -> dict[str, tuple[float, float, str]]:
        """Per limb pair: (mean error as danced, mean error with the sides swapped, how they swap).

        A swap can look two ways: the move mirrored onto the other limb (the reference lifts its right
        arm out to its side, the dancer the left arm out to the other side) or copied onto it.
        """
        t_ref, t_comp = self._pairs(a, b, lag)
        out = {}
        if len(t_ref) < 3:
            return out
        idx = {n: i for i, n in enumerate(LIMB_NAMES)}
        ur, uc = self.u_ref[t_ref], (self.u_comp if u_comp is None else u_comp)[t_comp]
        for name, (left, right) in PAIRS.items():
            L, R = [idx[n] for n in left], [idx[n] for n in right]

            def err(x_l, x_r):
                return _nanmean(np.concatenate([_angle_deg(uc[:, L], x_l), _angle_deg(uc[:, R], x_r)]), min_frac=0.5)

            normal = err(ur[:, L], ur[:, R])
            swapped, how = min((err(_flip(ur[:, R]), _flip(ur[:, L])), "mirrored"), (err(ur[:, R], ur[:, L]), "copied"),
                               key=lambda x: np.nan_to_num(x[0], nan=1e9))
            out[name] = (normal, swapped, how)
        return out

    def _is_swap(self, normal: float, swapped: float) -> bool:
        return (np.isfinite(normal) and np.isfinite(swapped) and normal >= self.params.theta_free_deg + 15
                and normal - swapped >= SWAP_GAIN_DEG and swapped <= self.params.theta_max_deg)

    def _residual_err(self, a: int, b: int, lag: np.ndarray, u_comp: np.ndarray) -> float:
        """Mean limb error (arms and legs, by score weight) left at `lag` once any side swap is undone."""
        errs, weights = [], []
        for name, (normal, swapped, _) in self._pair_errors(a, b, lag, u_comp).items():
            e = swapped if self._is_swap(normal, swapped) else normal
            if np.isfinite(e):
                cols = [LIMB_NAMES.index(n) for side in PAIRS[name] for n in side]
                errs.append(e)
                weights.append(float(self.series.limb_weights[cols].sum()))
        return float(np.average(errs, weights=weights)) if errs else float("nan")

    def _side_swaps(self, a: int, b: int, lag: np.ndarray) -> list[Reason]:
        """Arms or legs swapped: the dancer does the move with the other side's limbs."""
        t_ref, _ = self._pairs(a, b, lag)
        out = []
        for name, (normal, swapped, how) in self._pair_errors(a, b, lag).items():
            if not self._is_swap(normal, swapped):
                continue
            left, right = PAIRS[name]
            L, R = [LIMB_NAMES.index(n) for n in left], [LIMB_NAMES.index(n) for n in right]
            # Which side leads the move in the reference: the limb pointing furthest from hanging down.
            down = np.array([0.0, 1.0])
            lift = {side: _nanmean(_angle_deg(self.u_ref[t_ref][:, cols], down)) for side, cols in (("left", L), ("right", R))}
            lead = max(lift, key=lambda k: np.nan_to_num(lift[k]))
            expected = self._own(lead)  # the dancer's own limb that should do the move
            used = "left" if expected == "right" else "right"
            out.append(Reason(
                kind="side_swap", severity="major", title=f"{name.capitalize()}s swapped",
                detail=f"Use your {expected} {name} here: you're doing this move with your {used} {name}. "
                       f"Your {name}s match the reference within {swapped:.0f}° when swapped, "
                       f"against {normal:.0f}° as danced.",
                evidence={"group": name, "expected_side": expected, "used_side": used,
                          "err_deg": round(normal, 1), "err_swapped_deg": round(swapped, 1), "swap": how,
                          "limbs": list(left + right)}))
        return out

    def _shapes(self, a: int, b: int, lag: np.ndarray) -> list[Reason]:
        """Body shapes that differ here (feet together vs apart, hands, facing), at the matched frames."""
        t_ref, t_comp = self._pairs(a, b, lag)
        if len(t_ref) < 3:
            return []
        out = []
        for name, sh in SHAPE_SPECS.items():
            rv = np.minimum(self.shape_ref[name][t_ref], sh.clip)
            cv = np.minimum(self.shape_comp[name][t_comp], sh.clip)
            d = cv - rv
            ok = np.isfinite(d)
            if ok.sum() < max(3, 0.5 * len(d)):
                continue
            # A shape is often off for only part of a moment (opening the feet before the reference
            # does): report it if it's off for a third of the moment, with the numbers from those frames.
            sign = 1.0 if np.mean(d[ok]) >= 0 else -1.0
            off = ok & (sign * d >= sh.minor)
            if off.sum() < max(3, len(d) / 3):
                continue
            r, c = float(np.mean(rv[off])), float(np.mean(cv[off]))
            rw, cw = sh.words(r), sh.words(c)
            label = {"stance": "feet", "hands": "hands", "facing": "body"}[name]
            words = (f"the reference's {label} {'is' if label == 'body' else 'are'} {rw}, yours {cw}" if rw != cw
                     else f"both {rw}, but yours {'more' if c > r else 'less'} so")
            out.append(Reason(
                kind="shape", severity="major" if abs(c - r) >= sh.major else "minor", title=sh.fix(c, r),
                detail=f"{_cap(words)} ({name}: yours {sh.fmt(c)}, the reference's {sh.fmt(r)}).",
                evidence={"feature": name, "fix": sh.fix(c, r), "unit": sh.unit,
                          "yours": shape_display(sh, c), "reference": shape_display(sh, r),
                          "yours_words": cw, "reference_words": rw, "yours_is": "more" if c > r else "less"}))
        return out

    def _movement(self, a: int, b: int, lag: np.ndarray) -> list[Reason]:
        """Arms or legs that barely move (or move far more) where the reference moves."""
        t_ref, t_comp = self._pairs(a, b, lag)
        if len(t_ref) < 4:
            return []
        out = []
        for group, names in MOVE_GROUPS.items():
            cols = [LIMB_NAMES.index(n) for n in names]
            ref_v = _angle_deg(self.u_ref[t_ref[1:], :][:, cols], self.u_ref[t_ref[:-1], :][:, cols]) * self.fps
            comp_v = _angle_deg(self.u_comp[t_comp[1:], :][:, cols], self.u_comp[t_comp[:-1], :][:, cols]) * self.fps
            rv, cv = _nanmean(ref_v, min_frac=0.5), _nanmean(comp_v, min_frac=0.5)
            if not (np.isfinite(rv) and np.isfinite(cv)) or rv < MIN_REF_MOTION_DEG_S:
                continue
            ratio = cv / rv
            if TOO_LITTLE <= ratio <= TOO_MUCH:
                continue
            little = ratio < TOO_LITTLE
            out.append(Reason(
                kind="movement", severity="major" if little and ratio < 0.15 else "minor",
                title=(f"{group.capitalize()} {'barely move' if ratio < 0.15 else 'move too little'}" if little
                       else f"Extra {group[:-1]} movement"),
                detail=(f"Your {group} move at {ratio:.0%} of the reference's speed here "
                        f"({cv:.0f}°/s vs {rv:.0f}°/s): {'you may have missed or held this move' if little else 'there is movement the reference does not have'}."),
                evidence={"group": group, "speed_ratio": round(ratio, 2), "yours_deg_s": round(cv),
                          "reference_deg_s": round(rv)}))
        return out

    def _visibility(self, a: int, b: int) -> Reason | None:
        worst = None  # (fraction, who, limb)
        for who, u in (("reference", self.u_ref), ("yours", self.u_comp)):
            vis = np.isfinite(u[a:b, :, 0]).mean(axis=0)  # per limb
            vis[[i for i, n in enumerate(LIMB_NAMES) if n in SHAPES]] = np.inf
            k = int(np.argmin(vis))
            if worst is None or vis[k] < worst[0]:
                worst = (float(vis[k]), who, LIMB_NAMES[k])
        frac, who, limb = worst
        if frac >= VIS_MINOR:
            return None
        # u_comp is in the scored orientation, so its limb names are the reference's; name the
        # dancer's own limb when talking about "your" video.
        name = f"The reference dancer's {limb_label(limb)}" if who == "reference" else f"Your {self._own(limb_label(limb))}"
        return Reason(kind="pose_visibility", severity="major" if frac < VIS_MAJOR else "minor",
                      title="Low tracking confidence",
                      detail=f"{name} was tracked in only {frac:.0%} of frames here "
                             f"(occluded, blurred or out of frame), so this part of the score is less reliable.",
                      evidence={"visible_frac": round(frac, 3), "video": who, "limb": limb})

    def _confidence(self) -> Reason | None:
        c = self.alignment_confidence
        if c >= CONF_MINOR:
            return None
        return Reason(kind="alignment_confidence", severity="major" if c < CONF_MAJOR else "minor",
                      title="Low audio-alignment confidence",
                      detail=f"The two videos were lined up by their audio with only {c:.0%} confidence. "
                             f"If that alignment is wrong, frames are compared at the wrong moments.",
                      evidence={"alignment_confidence": c})

    # -------------------------------------------------------------------------------- whole clip
    def overall(self, seg_expl: list[SegmentExplanation], pct_flagged: float | None,
                overall_score: float | None, freestyle: list[FreestyleSpan] | None = None,
                score_with_freestyle: float | None = None, score_as_recorded: float | None = None) -> Explanation:
        p, s = self.params, self.series
        weights = s.limb_weights
        total_w = float(weights.sum())
        parts = []
        for part in BODY_PARTS:
            cols = [k for k, q in enumerate(LIMB_PART) if q == part]
            m = _nanmean(s.part_scores[part])
            parts.append(PartBreakdown(part=part, mean_score=round(m, 1) if np.isfinite(m) else None,
                                       weight_share=round(float(weights[cols].sum()) / total_w, 3)))
        considered = ~self.excluded  # freestyle frames are neither tracked nor untracked
        coverage = float(np.isfinite(s.score[considered]).mean()) if considered.any() else 0.0
        lags = s.lag[np.isfinite(s.lag)] - self.center
        median_lag_s = round(float(np.median(lags)) / self.fps, 3) if len(lags) else None

        reasons: list[Reason] = []
        # The whole-video shift was removed before scoring: say so once, here, with what it would cost.
        offset_reason = None
        if self.center:
            sh = self.center / self.fps
            when = "late" if sh > 0 else "early"
            recorded = (f" (as recorded, without removing it, the score would be {score_as_recorded:.0f})"
                        if score_as_recorded is not None else "")
            offset_reason = Reason(
                kind="timing", severity="info", title=f"Whole video {when} by {abs(sh):.2f} s",
                detail=f"Your whole performance is {abs(sh):.2f} s {when} compared with the reference. This constant "
                       f"shift was removed before scoring{recorded}, so the score and the flagged moments show "
                       f"what is off beyond it. If you really were {when}, start every move "
                       f"{'later' if when == 'early' else 'sooner'}; if your recording's sound and picture were "
                       f"out of sync, ignore this.",
                evidence={"global_shift_s": round(float(sh), 3), "shift_s": round(float(sh), 3),
                          "score_as_recorded": score_as_recorded, "score": overall_score})
            reasons.append(offset_reason)
        if median_lag_s is not None and abs(median_lag_s) * self.fps >= 2:
            reasons.append(self._tolerated_lag(median_lag_s, where="overall"))

        # Weak parts that carry real weight (a consequence, not the cause, if the clip is offset).
        weak = sorted((bp for bp in parts if bp.mean_score is not None and bp.weight_share >= 0.08
                       and bp.mean_score < p.good_score), key=lambda bp: bp.mean_score)
        if weak:
            bits = [f"{self._own(part_label(bp.part))} {bp.mean_score:.0f} ({bp.weight_share:.0%} of the score)"
                    for bp in weak[:3]]
            names = [self._own(part_label(bp.part)) for bp in weak[:2]]
            sev = "major" if weak[0].mean_score < p.flag_threshold else "minor"
            reasons.append(Reason(
                kind="limbs", severity=sev, title=f"Lowest match: {' and '.join(names)}",
                detail="Average match by body part: " + ", ".join(bits) + ". Parts the reference moves more "
                       "count more toward the score.",
                evidence={bp.part: bp.mean_score for bp in weak}))

        # Segment causes, aggregated.
        n_timing = sum(any(r.kind == "timing" and r.severity == "major" for r in e.reasons) for e in seg_expl)
        n_mirror = sum(any(r.kind == "mirroring" for r in e.reasons) for e in seg_expl)
        if n_timing:
            reasons.append(Reason(kind="timing", severity="minor",
                                  title=(f"{n_timing} flagged moments are timing slips" if n_timing > 1
                                         else "1 flagged moment is a timing slip"),
                                  detail=f"In {n_timing} of {len(seg_expl)} flagged moments the right move was danced "
                                         f"early or late; see each moment for the measured shift.",
                                  evidence={"timing_segments": n_timing, "segments": len(seg_expl)}))

        mm, mo = self.decision.mean_mirrored, self.decision.mean_original
        if self.decision.mirrored:
            reasons.append(Reason(kind="mirroring", severity="info", title="Scored as a mirror image",
                                  detail=f"You danced the choreography mirrored, so your left was compared with the "
                                         f"reference's right (mirrored match {mm:.0f} vs {mo:.0f} un-mirrored). "
                                         f"This is not penalised.",
                                  evidence={"mean_mirrored": round(mm, 1), "mean_original": round(mo, 1)}))
        if n_mirror:
            reasons.append(Reason(kind="mirroring", severity="minor",
                                  title=f"Orientation switches in {n_mirror} moment{'s' if n_mirror > 1 else ''}",
                                  detail=f"{n_mirror} flagged moment{'s' if n_mirror > 1 else ''} match better in the "
                                         f"other orientation than the rest of the video.",
                                  evidence={"mirror_segments": n_mirror}))

        for group in PAIRS:
            n = sum(any(r.kind == "side_swap" and r.evidence["group"] == group for r in e.reasons) for e in seg_expl)
            if n:
                reasons.append(Reason(kind="side_swap", severity="minor",
                                      title=f"{group.capitalize()}s swapped in {n} moment{'s' if n > 1 else ''}",
                                      detail=f"In {n} of {len(seg_expl)} flagged moments you did the move with the "
                                             f"other {group}; see each moment for which one to use.",
                                      evidence={"group": group, "moments": n, "segments": len(seg_expl)}))

        if coverage < 0.9:
            reasons.append(Reason(kind="pose_visibility", severity="major" if coverage < 0.6 else "minor",
                                  title="Dancer not tracked in parts of the video",
                                  detail=f"A full pose was found in both videos for {coverage:.0%} of frames. "
                                         f"Untracked frames are left out of the score rather than counted as wrong.",
                                  evidence={"pose_coverage": round(coverage, 3)}))
        conf = self._confidence()
        if conf:
            reasons.append(conf)
        reasons += self._freestyle_reasons(freestyle or [], overall_score, score_with_freestyle)

        reasons = _sorted(reasons)
        return Explanation(summary=self._summary(overall_score, reasons, pct_flagged), reasons=reasons,
                           parts=parts, limb_weights={n: round(float(w), 3) for n, w in zip(LIMB_NAMES, weights)},
                           pct_frames_flagged=None if pct_flagged is None else round(pct_flagged, 1),
                           pose_coverage=round(coverage, 3), median_lag_s=median_lag_s)

    @staticmethod
    def _freestyle_reasons(spans: list[FreestyleSpan], score: float | None,
                           with_fs: float | None) -> list[Reason]:
        out = []
        excl = [sp for sp in spans if sp.excluded]
        if excl:
            dur = sum(sp.end - sp.start for sp in excl)
            n = len(excl)
            effect = (f" Including {'it' if n == 1 else 'them'}, the score would be {with_fs:.0f} instead of "
                      f"{score:.0f}." if with_fs is not None and score is not None else "")
            n_user = sum(sp.source == "user" for sp in excl)
            how = ("marked by you" if n_user == n else "detected automatically" if n_user == 0
                   else f"{n_user} marked by you, {n - n_user} detected")
            out.append(Reason(kind="freestyle", severity="info",
                              title=f"{n} freestyle section{'s' if n > 1 else ''} not scored ({dur:.1f} s)",
                              detail=f"Freestyle sections ({how}) are left out because matching the reference "
                                     f"isn't expected there.{effect}",
                              evidence={"sections": n, "seconds": round(dur, 2), "score_with_freestyle": with_fs}))
        for sp in spans:
            if sp.source == "auto" and not sp.excluded:
                out.append(Reason(kind="freestyle", severity="minor",
                                  title=f"Possible freestyle at {sp.start:.1f}-{sp.end:.1f} s, still scored",
                                  detail=sp.note, evidence=sp.evidence))
        return out

    def _summary(self, score: float | None, reasons: list[Reason], pct_flagged: float | None) -> str:
        if score is None:
            return "No score: the dancer could not be tracked in enough frames of both videos."
        shift = next((r for r in reasons if "global_shift_s" in r.evidence), None)
        drivers = [r.title[0].lower() + r.title[1:] for r in reasons
                   if r.severity in ("major", "minor") and r is not shift][:2]
        flagged = f" {pct_flagged:.0f}% of the video was flagged." if pct_flagged else ""
        if shift:
            sh = shift.evidence["global_shift_s"]
            flagged += (f" The whole video is {abs(sh):.2f} s {'late' if sh > 0 else 'early'}; that constant shift "
                        f"is removed before scoring.")
        if score >= self.params.good_score and not drivers:
            return f"Score {score:.0f}: closely matches the reference throughout.{flagged}"
        if not drivers:
            return f"Score {score:.0f}: small differences spread across the body.{flagged}"
        return f"Score {score:.0f}, mainly because of: {'; '.join(drivers)}.{flagged}"


def frames_flagged_pct(score: np.ndarray, segments: list[RawSegment]) -> float | None:
    scored = np.isfinite(score)
    if not scored.any():
        return None
    flagged = np.zeros(len(score), bool)
    for g in segments:
        flagged[g.i0:g.i1] = True
    return 100.0 * float((flagged & scored).sum()) / float(scored.sum())
