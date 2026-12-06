"""Measured facts for coaching (Stage VI): the only material the coach may base advice on.

Every fact is computed from the scored poses, has a stable id the advice must cite, and a one-line
`text` with the numbers in it. Body parts are named from the dancer's own point of view: when the
performance was scored mirrored, the reference's left arm is matched with the dancer's right arm,
so the fact says "your right arm".

Per flagged moment (frames compared at the lag the scorer used):
  timing        early/late beyond the tolerance, or at its edge
  mirroring     section matches the other orientation better
                (when either explains the moment, the body details below are skipped: they would
                compare two different moves)
  joint_angle   elbow / knee bend that differs by >= JOINT_DIFF_DEG (180 = straight)
  limb_height   hands (vs shoulders) / knees (vs hips) peaking >= HEIGHT_DIFF lower or higher
  sharpness     arm / leg speed well below or above the reference's
  range         arm movements much smaller than the reference's
  direction     worst limbs pointing a different way
  tracking      caveat: limb poorly tracked, so the moment's numbers are less certain
Overall: score and weakest parts, timing tendency, mirroring, freestyle, alignment confidence, and
patterns (the same issue in several moments).
"""
from __future__ import annotations

import warnings
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from dancecv.contract import Results
from dancecv.explain import limb_label, part_label
from dancecv.normalize import J

JOINT_DIFF_DEG = 25.0
HEIGHT_DIFF = 0.35  # torso lengths
SLOW_RATIO, FAST_RATIO = 0.7, 1.4
SMALL_RANGE_RATIO = 0.65
MIN_REF_SPEED = 60.0  # deg/s: below this the reference limb group isn't really moving
MIN_DIRECTION_ERR = 45.0

FactKind = Literal["score", "timing", "mirroring", "side_swap", "movement", "shape", "freestyle", "alignment", "joint_angle",
                   "limb_height", "sharpness", "range", "direction", "tracking", "pattern"]


class Fact(BaseModel):
    id: str  # e.g. "m2.elbow.right" - advice cites these
    kind: FactKind
    moment: Optional[int] = None  # 1-based flagged moment; None = whole performance
    text: str  # one sentence for the dancer, numbers included
    values: dict = Field(default_factory=dict)
    importance: float = 0.5  # 0..1, for ordering
    caveat: bool = False  # True: limits confidence rather than suggesting a fix


class MomentFacts(BaseModel):
    moment: int
    start: float
    end: float
    mean_score: float
    facts: list[Fact]


class FactSheet(BaseModel):
    overall: list[Fact]
    moments: list[MomentFacts]
    mirrored: bool

    def all_facts(self) -> list[Fact]:
        return self.overall + [f for m in self.moments for f in m.facts]


# ------------------------------------------------------------------------------------- geometry
def _pts(poses: dict, which: str) -> np.ndarray:
    names = poses["joints"]
    flat = np.array([[np.nan if v is None else v for v in f] for f in poses[which]["points"]], float)
    arr = flat.reshape(len(flat), len(names), 2)
    order = [names.index(n) for n in sorted(J, key=J.get)]
    return arr[:, order]  # columns in dancecv.normalize.J order


def _norm(p: np.ndarray) -> np.ndarray:
    """Hip-centred, torso-scaled, y up."""
    hip = (p[:, J["l_hip"]] + p[:, J["r_hip"]]) / 2
    sho = (p[:, J["l_shoulder"]] + p[:, J["r_shoulder"]]) / 2
    torso = np.linalg.norm(sho - hip, axis=1)
    out = (p - hip[:, None]) / torso[:, None, None]
    out[..., 1] *= -1
    return out


def _angle(p: np.ndarray, a: str, b: str, c: str) -> np.ndarray:
    """Interior angle at joint b (degrees, 180 = straight)."""
    u, v = p[:, J[a]] - p[:, J[b]], p[:, J[c]] - p[:, J[b]]
    cos = np.sum(u * v, axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


SPEED_SPAN_S = 0.133  # measure angular speed over this span (robust to duplicated frames / jitter)


def _speed(p: np.ndarray, segs: list[tuple[str, str]], fps: float) -> np.ndarray:
    """(T,) mean angular speed (deg/s) of the given limb segments.

    p must be a contiguous run of frames: differentiating across lag-matched indices (which jump
    when the lag changes) would turn those jumps into fake speed. Directions are smoothed lightly and
    differenced over SPEED_SPAN_S, so keypoint jitter and the duplicated frames of a 24 -> 30 fps
    resample don't read as fast movement.
    """
    from dancecv.segments import nan_smooth

    h = max(1, int(round(SPEED_SPAN_S * fps / 2)))
    out = []
    for a, b in segs:
        d = p[:, J[b]] - p[:, J[a]]
        u = d / np.linalg.norm(d, axis=1, keepdims=True)
        u = np.stack([nan_smooth(u[:, 0], 3), nan_smooth(u[:, 1], 3)], axis=1)
        ang = np.arctan2(u[:, 1], u[:, 0])
        sp = np.full(len(p), np.nan)
        sp[h:-h] = np.abs(np.angle(np.exp(1j * (ang[2 * h:] - ang[:-2 * h])))) * fps / (2 * h)
        out.append(sp)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # frames with no visible limb -> NaN
        return np.degrees(np.nanmean(np.stack(out), axis=0))


def _spread(p: np.ndarray, a: str, b: str) -> float:
    d = p[:, J[b]] - p[:, J[a]]
    ok = np.all(np.isfinite(d), axis=1)
    if ok.sum() < 3:
        return float("nan")
    ang = np.arctan2(d[ok, 1], d[ok, 0])
    R = abs(np.mean(np.exp(1j * ang)))
    return float(np.degrees(np.sqrt(-2 * np.log(max(R, 1e-9)))))


def _q(x: np.ndarray, q: float) -> float:
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) >= 3 else float("nan")


def _m(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) >= 3 else float("nan")


def body_direction(screen_word: str, mirrored: bool) -> str:
    """Screen direction (dancecv.explain.direction_word) -> direction in the dancer's own body frame.

    Assumes the dancer faces the camera. Limb directions are measured in the scored orientation:
    the camera view when not mirrored, where screen-right is the dancer's own left; the flipped
    view when mirrored, where screen-right is the dancer's own right.
    """
    side = {"left": "right", "right": "left"} if not mirrored else {"left": "left", "right": "right"}
    vert, _, horiz = screen_word.partition("-") if "-" in screen_word else (
        (screen_word, "", "") if screen_word in ("up", "down") else ("", "", screen_word))
    if not horiz:
        return f"straight {vert}"
    if not vert:
        return f"out to your {side[horiz]}"
    return f"{vert} and to your {side[horiz]}"


def height_word(h: float, ref_point: str) -> str:
    """Height in torso lengths -> body landmark words."""
    if ref_point == "shoulders":  # hands
        for lim, w in ((0.9, "above the head"), (0.4, "at head height"), (0.0, "at shoulder height"),
                       (-0.5, "at chest height"), (-1.0, "at waist height")):
            if h >= lim:
                return w
        return "below the waist"
    for lim, w in ((0.0, "at hip height or higher"), (-0.4, "in a high lift"), (-0.75, "in a small lift")):  # knees
        if h >= lim:
            return w
    return "without lifting"


# ------------------------------------------------------------------------------------- facts
class _Ctx:
    def __init__(self, results: Results, poses: dict):
        self.r, self.fps, self.mirrored = results, results.fps, results.mirrored.global_
        T = len(results.frames.t)
        self.ref = _norm(_pts(poses, "reference")[:T])
        self.comp = _norm(_pts(poses, "comparison")[:T])
        self.lag = np.array([0 if v is None else v for v in results.frames.lag_frames], int)
        self.T = T
        arms = [("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist")]
        legs = [("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle")]
        self.groups = {"arms": arms, "legs": legs}
        # Limb speeds over each video's own continuous timeline; moments index into these.
        self.speed = {g: (_speed(self.ref, segs, self.fps), _speed(self.comp, segs, self.fps))
                      for g, segs in self.groups.items()}

    def own(self, side: str) -> str:
        """Reference side ('left'/'right') -> the dancer's own side that was matched with it."""
        return {"left": "right", "right": "left"}[side] if self.mirrored else side

    def frames(self, start: float, end: float, lag: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        """Reference frames of a span and the comparison frames matched with them (fixed `lag` if given)."""
        t = np.arange(int(round(start * self.fps)), min(self.T, int(round(end * self.fps))))
        return t, np.clip(t + (self.lag[t] if lag is None else lag), 0, self.T - 1)


def _moment_facts(ctx: _Ctx, k: int, seg) -> list[Fact]:
    mid = f"m{k}"
    # If the dancer is early/late here, measure the body at the timing that matches (the move they
    # danced vs the move it should be), so position problems on top of a timing slip are found too.
    shift = next((r.evidence for r in seg.reasons or [] if r.kind == "timing" and "lag_frames" in r.evidence
                  and not r.evidence.get("other_orientation")), None)
    t, tc = ctx.frames(seg.start, seg.end, None if shift is None else shift["lag_frames"])
    R, C = ctx.ref[t], ctx.comp[tc]
    facts: list[Fact] = []

    # Timing / mirroring / tracking: reuse the explanation's measured findings.
    for r in seg.reasons or []:
        ev = r.evidence
        if r.kind == "timing" and r.severity == "major" and "shift_s" in ev:
            s = ev["shift_s"]
            facts.append(Fact(id=f"{mid}.timing", kind="timing", moment=k, importance=0.95,
                              values={"shift_s": abs(s), "direction": "late" if s > 0 else "early",
                                      "score_if_shifted": ev["score_if_shifted"], "score": ev["score"]},
                              text=f"You are about {abs(s):.2f} s {'late' if s > 0 else 'early'} here: your moves "
                                   f"match the reference when shifted by that much (score {ev['score_if_shifted']:.0f} "
                                   f"instead of {ev['score']:.0f})."))
        elif r.kind == "timing" and ev.get("at_edge"):
            s = ev["lag_s"]
            facts.append(Fact(id=f"{mid}.timing", kind="timing", moment=k, importance=0.5,
                              values={"lag_s": abs(s), "direction": "late" if s > 0 else "early"},
                              text=f"You are at least {abs(s):.2f} s {'late' if s > 0 else 'early'} here, the most "
                                   f"the timing tolerance allows."))
        elif r.kind == "mirroring":
            facts.append(Fact(id=f"{mid}.mirroring", kind="mirroring", moment=k, importance=0.85,
                              values=dict(ev), text=r.detail))
        elif r.kind == "side_swap":
            facts.append(Fact(id=f"{mid}.swap.{ev['group']}", kind="side_swap", moment=k, importance=0.9,
                              values={key: ev[key] for key in ("group", "expected_side", "used_side", "err_deg",
                                                               "err_swapped_deg")},
                              text=r.detail))
        elif r.kind == "shape":
            facts.append(Fact(id=f"{mid}.{ev['feature']}", kind="shape", moment=k,
                              importance=0.85 if r.severity == "major" else 0.6,
                              values=dict(ev), text=r.detail))
        elif r.kind == "movement":
            facts.append(Fact(id=f"{mid}.movement.{ev['group']}", kind="movement", moment=k,
                              importance=0.8 if ev["speed_ratio"] < 1 else 0.6,
                              values={"group": ev["group"], "speed_ratio_pct": round(100 * ev["speed_ratio"]),
                                      "yours_deg_s": ev["yours_deg_s"], "reference_deg_s": ev["reference_deg_s"],
                                      "yours_is": "less" if ev["speed_ratio"] < 1 else "more"},
                              text=r.detail))
        elif r.kind == "pose_visibility":
            facts.append(Fact(id=f"{mid}.tracking", kind="tracking", moment=k, importance=0.3, caveat=True,
                              values=dict(ev), text=r.detail))

    # A section danced in the other orientation: per-side body numbers would compare opposite limbs.
    if any(f.kind == "mirroring" for f in facts):
        return sorted(facts, key=lambda f: (f.caveat, -f.importance))
    swapped = {f.values["group"] for f in facts if f.kind == "side_swap"}  # "arm" / "leg"
    moving = {f.values["group"] for f in facts if f.kind == "movement"}  # "arms" / "legs"

    # Joint angles (elbows, knees).
    # Limbs already explained as swapped get no per-side detail (it would compare the wrong limbs).
    for joint, (a, b, c) in {"elbow": ("shoulder", "elbow", "wrist"), "knee": ("hip", "knee", "ankle")}.items():
        if {"elbow": "arm", "knee": "leg"}[joint] in swapped:
            continue
        for side in ("left", "right"):
            s = side[0]
            # The dancer's own joint that was matched with the reference's `side` joint.
            os_ = ctx.own(side)[0]
            ra = _m(_angle(R, f"{s}_{a}", f"{s}_{b}", f"{s}_{c}"))
            ca = _m(_angle(C, f"{os_}_{a}", f"{os_}_{b}", f"{os_}_{c}"))
            if not (np.isfinite(ra) and np.isfinite(ca)) or abs(ra - ca) < JOINT_DIFF_DEG:
                continue
            more = "straighter" if ca > ra else "more bent"
            facts.append(Fact(
                id=f"{mid}.{joint}.{ctx.own(side)}", kind="joint_angle", moment=k,
                importance=min(1.0, abs(ra - ca) / 90),
                values={"joint": joint, "side": ctx.own(side), "yours_deg": round(ca), "reference_deg": round(ra),
                        "yours_is": more},
                text=f"Your {ctx.own(side)} {joint} averages {ca:.0f}° here, the reference's {ra:.0f}° "
                     f"(180° = straight): yours is {more}."))

    # Limb height (hands vs shoulders, knees vs hips): peak over the moment.
    for part, (jn, base) in {"hand": ("wrist", "shoulder"), "knee": ("knee", "hip")}.items():
        if {"hand": "arm", "knee": "leg"}[part] in swapped:
            continue
        for side in ("left", "right"):
            s, os_ = side[0], ctx.own(side)[0]
            rb = (R[:, J[f"l_{base}"], 1] + R[:, J[f"r_{base}"], 1]) / 2
            cb = (C[:, J[f"l_{base}"], 1] + C[:, J[f"r_{base}"], 1]) / 2
            rh = _q(R[:, J[f"{s}_{jn}"], 1] - rb, 95)
            ch = _q(C[:, J[f"{os_}_{jn}"], 1] - cb, 95)
            if not (np.isfinite(rh) and np.isfinite(ch)) or abs(rh - ch) < HEIGHT_DIFF:
                continue
            where = "shoulders" if part == "hand" else "hips"
            rw, cw = height_word(rh, where), height_word(ch, where)
            lower = ch < rh
            facts.append(Fact(
                id=f"{mid}.height.{part}.{ctx.own(side)}", kind="limb_height", moment=k,
                importance=min(1.0, abs(rh - ch) / 1.0),
                values={"part": part, "side": ctx.own(side), "yours_peak": round(ch, 1), "reference_peak": round(rh, 1),
                        "yours_words": cw, "reference_words": rw, "yours_is": "lower" if lower else "higher"},
                text=f"Your {ctx.own(side)} {part} peaks {cw} ({ch:+.1f} torso lengths from the {where}); the "
                     f"reference's peaks {rw} ({rh:+.1f}): yours is {'lower' if lower else 'higher'}."))

    # Sharpness (speed) and range for arms and legs.
    for g, segs in ctx.groups.items():
        if g in moving:  # the movement fact already says how much less/more this group moves
            continue
        rs, cs = _q(ctx.speed[g][0][t], 90), _q(ctx.speed[g][1][tc], 90)
        if np.isfinite(rs) and np.isfinite(cs) and rs >= MIN_REF_SPEED:
            ratio = cs / rs
            if ratio < SLOW_RATIO or ratio > FAST_RATIO:
                softer = ratio < SLOW_RATIO
                facts.append(Fact(
                    id=f"{mid}.sharpness.{g}", kind="sharpness", moment=k,
                    importance=min(1.0, abs(1 - ratio)),
                    values={"group": g, "speed_ratio_pct": round(100 * ratio), "yours_deg_s": round(cs),
                            "reference_deg_s": round(rs), "yours_is": "softer" if softer else "faster"},
                    text=f"Your {g} move at {100 * ratio:.0f}% of the reference's speed here "
                         f"({'softer and slower' if softer else 'faster and bigger'} than the reference's hits)."))
        if g == "arms":
            r_sp = np.nanmean([_spread(R, a, b) for a, b in segs])
            c_sp = np.nanmean([_spread(C, a, b) for a, b in segs])
            if np.isfinite(r_sp) and np.isfinite(c_sp) and r_sp >= 20 and c_sp / r_sp < SMALL_RANGE_RATIO:
                facts.append(Fact(
                    id=f"{mid}.range.arms", kind="range", moment=k, importance=min(1.0, 1 - c_sp / r_sp),
                    values={"range_ratio_pct": round(100 * c_sp / r_sp)},
                    text=f"Your arm movements cover about {100 * c_sp / r_sp:.0f}% of the reference's range here: "
                         f"they are smaller."))

    # Directions of the worst limbs, in the dancer's own body frame (see body_direction).
    def in_swapped(limb: str) -> bool:
        return ("arm" in swapped and limb.endswith(("upper_arm", "forearm"))) or \
            ("leg" in swapped and limb.endswith(("thigh", "shin")))

    limb_errors = [le for le in seg.limb_errors or [] if not in_swapped(le.limb)]
    for le in limb_errors[:2]:
        if le.mean_err_deg < MIN_DIRECTION_ERR or not (le.ref_direction and le.comp_direction) \
                or le.ref_direction == le.comp_direction:
            continue
        own = limb_label(le.limb)
        if ctx.mirrored and own.split()[0] in ("left", "right"):
            own = ctx.own(own.split()[0]) + " " + own.split(" ", 1)[1]
        yours, ref = body_direction(le.comp_direction, ctx.mirrored), body_direction(le.ref_direction, ctx.mirrored)
        facts.append(Fact(
            id=f"{mid}.direction.{le.limb}", kind="direction", moment=k, importance=min(1.0, le.mean_err_deg / 120),
            values={"limb": own, "error_deg": round(le.mean_err_deg), "yours": yours, "reference": ref,
                    "yours_on_screen": le.comp_direction, "reference_on_screen": le.ref_direction},
            text=f"Your {own} points {yours}; to match the reference it should point {ref} "
                 f"({le.mean_err_deg:.0f}° off, directions as you face the camera)."))

    return sorted(facts, key=lambda f: (f.caveat, -f.importance))


def _overall_facts(ctx: _Ctx, moments: list[MomentFacts]) -> list[Fact]:
    r = ctx.r
    out: list[Fact] = []
    if r.overall_score is not None:
        out.append(Fact(id="overall.score", kind="score", importance=0.6,
                        values={"score": round(r.overall_score), "moments": len(moments)},
                        text=f"Overall score {r.overall_score:.0f}/100 with {len(moments)} flagged "
                             f"moment{'s' if len(moments) != 1 else ''}."))
    ex = r.explanation
    if ex:
        weak = sorted((p for p in ex.parts if p.mean_score is not None and p.weight_share >= 0.08),
                      key=lambda p: p.mean_score)[:2]
        if weak and weak[0].mean_score < 80:
            out.append(Fact(id="overall.weakest_parts", kind="score", importance=0.8,
                            values={p.part: round(p.mean_score) for p in weak},
                            text="Weakest body parts overall: " + ", ".join(
                                f"{part_label(p.part) if not ctx.mirrored else _own_part(ctx, p.part)} "
                                f"{p.mean_score:.0f}/100" for p in weak) + "."))
        for reason in ex.reasons:
            if reason.kind == "timing" and "global_shift_s" in reason.evidence:
                out.append(Fact(id="overall.offset", kind="timing", importance=0.95, values=dict(reason.evidence),
                                text=reason.detail))
            if reason.kind == "alignment_confidence":
                out.append(Fact(id="overall.alignment", kind="alignment", importance=0.4, caveat=True,
                                values=dict(reason.evidence), text=reason.detail))
    if ctx.mirrored:
        out.append(Fact(id="overall.mirrored", kind="mirroring", importance=0.3,
                        values={"mirrored": True},
                        text="You danced it mirrored (as if facing a mirror); that is fine and not penalised. "
                             "Sides in these facts are your own left and right."))
    fs = [f for f in r.freestyle_segments if f.excluded]
    if fs:
        out.append(Fact(id="overall.freestyle", kind="freestyle", importance=0.2,
                        values={"sections": len(fs), "seconds": round(sum(f.end - f.start for f in fs), 1)},
                        text=f"{len(fs)} freestyle section{'s' if len(fs) > 1 else ''} "
                             f"({sum(f.end - f.start for f in fs):.1f} s) {'were' if len(fs) > 1 else 'was'} "
                             f"left out of the score."))

    # Whole-performance energy: limb speed over each full video (not just flagged moments).
    for g in ("arms", "legs"):
        rs, cs = ctx.speed[g]
        r90, c90 = _q(rs, 90), _q(cs, 90)
        if np.isfinite(r90) and np.isfinite(c90) and r90 >= MIN_REF_SPEED:
            ratio = c90 / r90
            if ratio < 0.8 or ratio > 1.25:
                out.append(Fact(id=f"overall.sharpness.{g}", kind="sharpness", importance=0.7,
                                values={"group": g, "speed_ratio_pct": round(100 * ratio),
                                        "yours_is": "softer" if ratio < 1 else "faster"},
                                text=f"Across the whole performance your {g} move at {100 * ratio:.0f}% of the "
                                     f"reference's speed ({'softer and slower' if ratio < 1 else 'faster and bigger'})."))

    # Timing tendency across moments.
    dirs = [f.values["direction"] for m in moments for f in m.facts if f.kind == "timing"]
    if len(dirs) >= 2:
        late = dirs.count("late")
        main = "late" if late >= len(dirs) - late else "early"
        n = max(late, len(dirs) - late)
        if n >= 2:
            out.append(Fact(id="overall.timing_tendency", kind="pattern", importance=0.85,
                            values={"direction": main, "moments": n, "of": len(moments)},
                            text=f"You run {main} in {n} of {len(moments)} flagged moments."))

    # Recurring issues: same kind on the same body part in >= 2 moments.
    groups: dict[tuple, list[int]] = {}
    for m in moments:
        for f in m.facts:
            if f.kind in ("joint_angle", "limb_height", "sharpness", "range"):
                key = (f.kind, f.values.get("joint") or f.values.get("part") or f.values.get("group", "arms"),
                       f.values.get("side", ""), f.values.get("yours_is", ""))
                groups.setdefault(key, []).append(m.moment)
    for (kind, part, side, how), ks in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(ks) < 2:
            continue
        body = f"{side} {part}".strip()
        what = {"joint_angle": f"your {body} is {how}", "limb_height": f"your {body} is {how}",
                "sharpness": (f"your {body} move more softly and slowly than the reference's" if how == "softer"
                              else f"your {body} move faster than the reference's"),
                "range": "your arm moves are smaller"}[kind]
        out.append(Fact(id=f"overall.pattern.{kind}.{body.replace(' ', '_')}", kind="pattern", importance=0.9,
                        values={"kind": kind, "body": body, "how": how, "moments": ks, "of": len(moments)},
                        text=f"Recurring: {what} in {len(ks)} of {len(moments)} flagged moments "
                             f"(moments {', '.join(map(str, ks))})."))
    return sorted(out, key=lambda f: (f.caveat, -f.importance))


def _own_part(ctx: _Ctx, part: str) -> str:
    side, _, rest = part.partition("_")
    return f"{ctx.own(side)} {rest}" if side in ("left", "right") and rest else part_label(part)


def build(results: Results, poses: dict) -> FactSheet:
    """Measured facts for every flagged moment and the whole performance."""
    ctx = _Ctx(results, poses)
    moments = [MomentFacts(moment=k, start=s.start, end=s.end, mean_score=s.mean_score,
                           facts=_moment_facts(ctx, k, s))
               for k, s in enumerate(results.segments, start=1)]
    return FactSheet(overall=_overall_facts(ctx, moments), moments=moments, mirrored=ctx.mirrored)
