"""Explain why a score was assigned: measured causes for the overall score and each flagged segment.

Every reason is backed by a number computed from the same pose data the score uses:

  limbs                 which limbs differ, by how many degrees, and in which screen direction
  timing                tolerated lag inside the window, or a better match at a larger shift
                        (= the move is right but early/late, rather than a wrong move)
  mirroring             the chosen orientation, and sections that match the other orientation better
  pose_visibility       share of frames in which the limbs were actually tracked
  alignment_confidence  confidence of the audio alignment the frame pairing relies on
"""
from __future__ import annotations

from dataclasses import dataclass

import re

import numpy as np

from dancecv.config import Params
from dancecv.contract import BODY_PARTS, Explanation, FreestyleSpan, LimbError, PartBreakdown, Reason
from dancecv.normalize import mirror
from dancecv.scoring import LIMB_NAMES, LIMB_PART, LIMB_WEIGHTS, MirrorDecision, limb_units, score_at_lag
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
# Scores at or above this read as "good" (matches the UI's green).
GOOD_SCORE = 80.0
# Only arm/leg limbs get a direction word; lines (shoulders/hips/torso/head) read badly as directions.
DIRECTIONAL = {"l_upper_arm", "l_forearm", "r_upper_arm", "r_forearm", "l_thigh", "l_shin", "r_thigh", "r_shin"}
_SEVERITY_RANK = {"major": 0, "minor": 1, "info": 2}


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
        # Frame scores at every fixed lag in +-WIDE_LAG_S, for both orientations: (2, K, T).
        # Index 0 = chosen orientation, 1 = the other one (a large time shift can make the mirror
        # decision, which only searches the small lag window, pick the wrong orientation).
        W = max(self.window + 1, int(round(WIDE_LAG_S * fps)))
        self.wide_lags = np.arange(-W, W + 1)
        u_other = limb_units(comp_pts[:T] if decision.mirrored else mirror(comp_pts[:T]))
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
        outside = np.abs(self.wide_lags) > self.window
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

    # ----------------------------------------------------------------------------------- segments
    def segment(self, seg: RawSegment) -> SegmentExplanation:
        a, b = seg.i0, seg.i1
        p = self.params
        reasons: list[Reason] = []

        # Timing: tolerated lag inside the window, and a better match outside it.
        lags = self.series.lag[a:b]
        lags = lags[np.isfinite(lags)]
        median_lag_s = round(float(np.median(lags)) / self.fps, 3) if len(lags) else None
        timing = self._shifted_match(a, b, seg.mean_score)
        if timing:
            reasons.append(timing)
        elif median_lag_s is not None and abs(median_lag_s) * self.fps >= 2:
            reasons.append(self._tolerated_lag(median_lag_s))

        mirroring = self._other_orientation(a, b)
        if mirroring:
            reasons.append(mirroring)

        limb_errors = self._limb_errors(a, b)
        limb_reason = self._limb_reason(limb_errors, cause_found=bool(timing or mirroring))
        if limb_reason:
            reasons.append(limb_reason)

        vis = self._visibility(a, b)
        if vis:
            reasons.append(vis)
        conf = self._confidence()
        if conf:
            reasons.append(conf)
        if not reasons:  # always say something: fall back to the raw score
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
        if best - current < TIMING_GAIN or best < self.params.flag_threshold:
            return None
        s = k / self.fps
        when = "late" if k > 0 else "early"
        return Reason(
            kind="timing", severity="major", title=f"Running {abs(s):.2f} s {when}",
            detail=f"Your moves here match the reference if shifted {abs(s):.2f} s{self._orientation_note(other)} "
                   f"(score {best:.0f} instead of {current:.0f}). That is outside the "
                   f"±{self.params.lag_window_s:.1f} s tolerance, so this is a timing issue rather than a wrong move.",
            evidence={"shift_s": round(s, 3), "score_if_shifted": round(best, 1), "score": round(current, 1),
                      "tolerance_s": self.params.lag_window_s, "other_orientation": other})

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

    def _limb_errors(self, a: int, b: int) -> list[LimbError]:
        err = self.series.limb_err_deg[a:b]
        lag = self.series.lag[a:b]
        out = []
        for k, name in enumerate(LIMB_NAMES):
            e = _nanmean(err[:, k], min_frac=0.5)
            if not np.isfinite(e):
                continue
            ref_dir = comp_dir = None
            if name in DIRECTIONAL:
                # Compare the frames that were actually scored against each other (ref t vs comp t+lag).
                t = np.arange(a, b)
                ok = np.isfinite(lag)
                tc = np.clip(t[ok] + lag[ok].astype(int), 0, self.T - 1)
                mr, mc = _mean_dir(self.u_ref[t[ok], k]), _mean_dir(self.u_comp[tc, k])
                ref_dir = direction_word(mr) if mr is not None else None
                comp_dir = direction_word(mc) if mc is not None else None
            out.append(LimbError(limb=name, part=LIMB_PART[k], mean_err_deg=round(e, 1),
                                 ref_direction=ref_dir, comp_direction=comp_dir))
        # Rank by error weighted by how much the limb counts toward the score.
        w = dict(zip(LIMB_NAMES, self.series.limb_weights / LIMB_WEIGHTS))
        return sorted(out, key=lambda le: -le.mean_err_deg * (0.5 + 0.5 * w[le.limb]))

    def _limb_reason(self, limb_errors: list[LimbError], cause_found: bool) -> Reason | None:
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
        return Reason(kind="limbs", severity="minor" if cause_found else "major", title=title,
                      detail=_cap("; ".join(bits)) + ".",
                      evidence={le.limb: le.mean_err_deg for le in bad})

    def _visibility(self, a: int, b: int) -> Reason | None:
        worst = None  # (fraction, who, limb)
        for who, u in (("reference", self.u_ref), ("yours", self.u_comp)):
            vis = np.isfinite(u[a:b, :, 0]).mean(axis=0)  # per limb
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
                score_with_freestyle: float | None = None) -> Explanation:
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
        lags = s.lag[np.isfinite(s.lag)]
        median_lag_s = round(float(np.median(lags)) / self.fps, 3) if len(lags) else None

        reasons: list[Reason] = []
        # Constant offset: does the whole clip match better at a fixed larger shift?
        offset_reason = None
        cur = s.mean()
        found = self._best_shift(0, self.T, min_frac=0.5)
        if found and np.isfinite(cur) and found[0] - cur >= GLOBAL_OFFSET_GAIN:
            best, k, other = found
            sh = k / self.fps
            when = "late" if sh > 0 else "early"
            offset_reason = Reason(
                kind="timing", severity="major", title=f"Whole video {when} by {abs(sh):.2f} s",
                detail=f"The whole performance matches better shifted by {abs(sh):.2f} s"
                       f"{self._orientation_note(other)} ({best:.0f} vs {cur:.0f}). Either you were consistently "
                       f"{when}, or the audio alignment is off.",
                evidence={"shift_s": round(float(sh), 3), "score_if_shifted": round(float(best), 1),
                          "score": round(float(cur), 1), "other_orientation": other})
            reasons.append(offset_reason)
        if offset_reason is None and median_lag_s is not None and abs(median_lag_s) * self.fps >= 2:
            reasons.append(self._tolerated_lag(median_lag_s, where="overall"))

        # Weak parts that carry real weight (a consequence, not the cause, if the clip is offset).
        weak = sorted((bp for bp in parts if bp.mean_score is not None and bp.weight_share >= 0.08
                       and bp.mean_score < GOOD_SCORE), key=lambda bp: bp.mean_score)
        if weak:
            bits = [f"{self._own(part_label(bp.part))} {bp.mean_score:.0f} ({bp.weight_share:.0%} of the score)"
                    for bp in weak[:3]]
            names = [self._own(part_label(bp.part)) for bp in weak[:2]]
            sev = "major" if weak[0].mean_score < p.flag_threshold and offset_reason is None else "minor"
            reasons.append(Reason(
                kind="limbs", severity=sev, title=f"Lowest match: {' and '.join(names)}",
                detail="Average match by body part: " + ", ".join(bits) + ". Parts the reference moves more "
                       "count more toward the score.",
                evidence={bp.part: bp.mean_score for bp in weak}))

        # Segment causes, aggregated.
        n_timing = sum(any(r.kind == "timing" and r.severity == "major" for r in e.reasons) for e in seg_expl)
        n_mirror = sum(any(r.kind == "mirroring" for r in e.reasons) for e in seg_expl)
        if n_timing and offset_reason is None:
            reasons.append(Reason(kind="timing", severity="minor",
                                  title=(f"{n_timing} flagged moments are timing slips" if n_timing > 1
                                         else "1 flagged moment is a timing slip"),
                                  detail=f"In {n_timing} of {len(seg_expl)} flagged moments the right move was danced "
                                         f"early or late; see each moment for the measured shift.",
                                  evidence={"timing_segments": n_timing, "segments": len(seg_expl)}))

        mm, mo = self.decision.mean_mirrored, self.decision.mean_original
        if self.decision.mirrored and not (offset_reason and offset_reason.evidence["other_orientation"]):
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

    @staticmethod
    def _summary(score: float | None, reasons: list[Reason], pct_flagged: float | None) -> str:
        if score is None:
            return "No score: the dancer could not be tracked in enough frames of both videos."
        drivers = [r.title[0].lower() + r.title[1:] for r in reasons if r.severity in ("major", "minor")][:2]
        flagged = f" {pct_flagged:.0f}% of the video was flagged." if pct_flagged else ""
        if score >= GOOD_SCORE and not drivers:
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
