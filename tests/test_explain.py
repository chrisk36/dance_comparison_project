"""Explanations on synthetic skeletons with known faults (no video / MediaPipe needed)."""
import numpy as np
import pytest

from dancecv import pipeline
from dancecv.config import Params
from dancecv.explain import Explainer, direction_word, limb_label
from dancecv.normalize import J, JOINT_NAMES, mirror
from dancecv.scoring import score_with_mirroring
from dancecv.segments import RawSegment

FPS = 30.0
T = 300


def dancer(T: int = T, seed: int = 0) -> np.ndarray:
    """(T, J, 2) pixel skeleton facing the camera, arms and legs moving non-periodically."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / FPS
    pts = np.zeros((T, len(JOINT_NAMES), 2))

    def wave(*freqs):
        ph = rng.uniform(0, 2 * np.pi, len(freqs))
        return sum(np.sin(2 * np.pi * f * t + p) for f, p in zip(freqs, ph)) / len(freqs)

    hip = np.array([200.0, 400.0])
    pts[:, J["l_hip"]] = hip + [20, 0]  # dancer's left appears on screen right
    pts[:, J["r_hip"]] = hip - [20, 0]
    pts[:, J["l_shoulder"]] = hip + [30, -150]
    pts[:, J["r_shoulder"]] = hip + [-30, -150]
    pts[:, J["nose"]] = hip + [0, -200]

    def chain(root, a, b, ang1, ang2, l1, l2):
        pts[:, a] = pts[:, root] + l1 * np.stack([np.cos(ang1), np.sin(ang1)], 1)
        pts[:, b] = pts[:, a] + l2 * np.stack([np.cos(ang2), np.sin(ang2)], 1)

    up_l = 0.3 + 1.4 * wave(0.37, 0.71, 1.13)
    up_r = np.pi - 0.3 - 1.4 * wave(0.41, 0.83, 1.07)
    chain(J["l_shoulder"], J["l_elbow"], J["l_wrist"], up_l, up_l + 1.2 * wave(0.53, 0.97), 60, 55)
    chain(J["r_shoulder"], J["r_elbow"], J["r_wrist"], up_r, up_r - 1.2 * wave(0.59, 1.21), 60, 55)
    th_l = np.pi / 2 - 0.5 * wave(0.29, 0.67)
    th_r = np.pi / 2 + 0.5 * wave(0.31, 0.61)
    chain(J["l_hip"], J["l_knee"], J["l_ankle"], th_l, th_l + 0.4 * wave(0.43), 80, 80)
    chain(J["r_hip"], J["r_knee"], J["r_ankle"], th_r, th_r - 0.4 * wave(0.47), 80, 80)
    return pts


def analyse(ref, comp, confidence=1.0, params=None):
    """The pipeline's analysis (global shift removal, freestyle, segments, explanations)."""
    a = pipeline.analyse(ref, comp, FPS, params or Params(), alignment_confidence=confidence)
    return a.decision, a.segs, a.seg_expl, a.explanation


def kinds(reasons, severity=None):
    return {r.kind for r in reasons if severity is None or r.severity == severity}


def covering(segs, seg_expl, a, b):
    """Explanations of segments overlapping frames [a, b)."""
    return [e for g, e in zip(segs, seg_expl) if g.i0 < b and g.i1 > a]


def test_identical_has_no_major_reasons():
    ref = dancer()
    decision, segs, _, overall = analyse(ref, ref.copy())
    assert decision.series.mean() == pytest.approx(100.0)
    assert segs == []
    assert not kinds(overall.reasons, "major")
    assert "closely matches" in overall.summary
    assert overall.pose_coverage == 1.0
    assert sum(p.weight_share for p in overall.parts) == pytest.approx(1.0, abs=0.01)


def test_late_section_is_explained_as_timing():
    ref = dancer()
    comp = ref.copy()
    comp[100:220] = ref[85:205]  # 15 frames (0.5 s) late in the middle
    _, segs, seg_expl, _ = analyse(ref, comp)
    hits = covering(segs, seg_expl, 110, 210)
    assert hits, "the late section should be flagged"
    timing = [r for e in hits for r in e.reasons if r.kind == "timing" and r.severity == "major"]
    assert timing, [r.title for e in hits for r in e.reasons]
    assert timing[0].evidence["shift_s"] == pytest.approx(0.5, abs=0.07)
    assert "late" in timing[0].title
    assert timing[0].evidence["score_if_shifted"] > timing[0].evidence["score"]


def test_small_lag_is_tolerated_not_flagged():
    ref = dancer()
    comp = np.roll(ref, 3, axis=0)  # 0.1 s late everywhere
    comp[:3] = ref[:3]
    decision, segs, _, overall = analyse(ref, comp)
    assert decision.series.mean() > 95
    assert not segs
    tol = [r for r in overall.reasons if r.kind == "timing" and r.severity == "info"]
    assert tol and tol[0].evidence["lag_s"] == pytest.approx(0.1, abs=0.035)


def test_mirrored_performance_is_info_not_penalty():
    ref = dancer()
    decision, segs, _, overall = analyse(ref, mirror(ref))
    assert decision.mirrored
    assert decision.series.mean() > 95
    mirr = [r for r in overall.reasons if r.kind == "mirroring"]
    assert mirr and mirr[0].severity == "info"


def test_section_in_other_orientation_is_explained():
    ref = dancer()
    comp = mirror(ref)
    comp[100:200] = ref[100:200]  # forgot to mirror this part
    decision, segs, seg_expl, _ = analyse(ref, comp)
    assert decision.mirrored
    hits = covering(segs, seg_expl, 110, 190)
    assert any(r.kind == "mirroring" and r.title == "Not mirrored in this section" for e in hits for r in e.reasons)


def test_wrong_arm_names_the_limb_and_directions():
    ref = dancer()
    comp = ref.copy()
    # Left forearm points straight down instead of following the choreography. One limb alone does
    # not push frames under the flag threshold, so explain the span directly.
    comp[100:200, J["l_wrist"]] = comp[100:200, J["l_elbow"]] + [0, 55]
    decision = score_with_mirroring(ref, comp, FPS, Params())
    ex = Explainer(ref, comp, decision, FPS, Params(), 1.0)
    e = ex.segment(RawSegment(100, 200, float(np.nanmean(decision.series.score[100:200])), 0.1, "low",
                              ["left_arm"]))
    assert e.limb_errors[0].limb == "l_forearm"
    assert e.limb_errors[0].comp_direction == "down"
    limbs = [r for r in e.reasons if r.kind == "limbs"]
    assert limbs and limbs[0].severity == "major" and "left forearm" in limbs[0].detail.lower()
    assert not [r for r in e.reasons if r.kind == "timing" and r.severity == "major"]


def test_occluded_limb_reports_low_visibility():
    ref = dancer()
    comp = ref.copy()
    comp[100:200, J["r_wrist"]] = np.nan
    decision = score_with_mirroring(ref, comp, FPS, Params())
    ex = Explainer(ref, comp, decision, FPS, Params(), 1.0)
    e = ex.segment(RawSegment(100, 200, 50.0, 0.2, "medium", ["right_arm"]))
    vis = [r for r in e.reasons if r.kind == "pose_visibility"]
    assert vis and vis[0].severity == "major"
    assert vis[0].evidence == {"visible_frac": 0.0, "video": "yours", "limb": "r_forearm"}


def test_low_alignment_confidence_is_reported():
    ref = dancer()
    _, _, _, overall = analyse(ref, ref.copy(), confidence=0.2)
    conf = [r for r in overall.reasons if r.kind == "alignment_confidence"]
    assert conf and conf[0].severity == "major"


def test_large_shift_beyond_one_second_is_found():
    ref = dancer()
    comp = ref.copy()
    comp[100:260] = ref[55:215]  # 1.5 s late
    _, segs, seg_expl, _ = analyse(ref, comp)
    timing = [r for e in covering(segs, seg_expl, 120, 250) for r in e.reasons
              if r.kind == "timing" and r.severity == "major"]
    assert timing and timing[0].evidence["shift_s"] == pytest.approx(1.5, abs=0.07)


def test_global_offset_is_removed_and_noted_once():
    ref = dancer()
    comp = np.full_like(ref, np.nan)
    comp[21:] = ref[:-21]  # whole video 0.7 s late
    decision, segs, _, overall = analyse(ref, comp)
    # Removed before scoring and reported once, as a note, not as a moment everywhere.
    assert decision.center == 21 and decision.series.mean() > 95 and segs == []
    shift = next(r for r in overall.reasons if "global_shift_s" in r.evidence)
    assert shift.severity == "info"  # removed before scoring: a note, not a penalty
    assert shift.kind == "timing" and shift.title == "Whole video late by 0.70 s"
    assert shift.evidence["global_shift_s"] == pytest.approx(0.7) and shift.evidence["score_as_recorded"] < 80
    assert "0.70 s late" in overall.summary and "removed before scoring" in overall.summary
    assert not [r for r in overall.reasons if r.kind == "limbs" and r.severity == "major"]


def test_helpers():
    assert limb_label("l_forearm") == "left forearm"
    assert limb_label("shoulder_line") == "shoulder line"
    assert direction_word(np.array([0.0, -1.0])) == "up"  # image y points down
    assert direction_word(np.array([-1.0, 1.0])) == "down-left"
    assert direction_word(np.array([np.nan, 1.0])) is None


# ---- moments list every problem ------------------------------------------------------------------

def reasons_in(segs, seg_expl, a, b):
    return [r for e in covering(segs, seg_expl, a, b) for r in e.reasons]


def fold_arm(pts, side, a, b):
    """Upper arm hanging down, forearm folded up: a clearly wrong arm shape."""
    out = pts.copy()
    sh, el, wr = J[f"{side}_shoulder"], J[f"{side}_elbow"], J[f"{side}_wrist"]
    out[a:b, el] = out[a:b, sh] + [0, 60]
    out[a:b, wr] = out[a:b, el] + [0, -55]
    return out


def test_rushing_and_a_wrong_arm_are_both_reported():
    ref = dancer()
    comp = ref.copy()
    comp[100:220] = ref[115:235]  # 0.5 s early here...
    comp = fold_arm(comp, "l", 100, 220)  # ...and the left arm is wrong as well
    _, segs, seg_expl, _ = analyse(ref, comp)
    found = reasons_in(segs, seg_expl, 110, 210)
    timing = [r for r in found if r.kind == "timing" and r.severity == "major"]
    limbs = [r for r in found if r.kind == "limbs" and r.severity == "major"]
    assert timing and "early" in timing[0].title, [r.title for r in found]
    assert limbs and "left" in limbs[0].detail.lower() and limbs[0].detail.startswith("Even at the right timing")


def test_rushing_alone_reports_no_body_problem():
    ref = dancer()
    comp = ref.copy()
    comp[100:220] = ref[115:235]
    _, segs, seg_expl, _ = analyse(ref, comp)
    found = reasons_in(segs, seg_expl, 110, 210)
    assert any(r.kind == "timing" and r.severity == "major" for r in found)
    assert not [r for r in found if r.kind in ("limbs", "side_swap") and r.severity == "major"]


def swap_sides_of(pts, chain, a, b):
    """The dancer does the reference's right-limb move with the left limb and vice versa, mirrored
    (reference lifts its right arm out to its side; the dancer lifts the left arm out to the other)."""
    out = pts.copy()
    flip = np.array([-1.0, 1.0])
    root, mid, end = chain
    for s, o in (("l", "r"), ("r", "l")):
        seg1 = pts[a:b, J[f"{o}_{mid}"]] - pts[a:b, J[f"{o}_{root}"]]
        seg2 = pts[a:b, J[f"{o}_{end}"]] - pts[a:b, J[f"{o}_{mid}"]]
        out[a:b, J[f"{s}_{mid}"]] = pts[a:b, J[f"{s}_{root}"]] + seg1 * flip
        out[a:b, J[f"{s}_{end}"]] = out[a:b, J[f"{s}_{mid}"]] + seg2 * flip
    return out


def one_sided(pts, chain, side, a, b):
    """A move done with one limb only: it swings out and up to its side; the other hangs down."""
    out = pts.copy()
    root, mid, end = chain
    t = np.arange(b - a) / FPS
    out_dir = 1.0 if side == "l" else -1.0  # the dancer's left appears on screen right
    ang = -np.pi / 2 + out_dir * (np.pi / 3 + 0.4 * np.sin(2 * np.pi * 0.7 * t))  # from straight up, tilted out
    other = "r" if side == "l" else "l"
    for s, direction in ((side, np.stack([np.cos(ang), np.sin(ang)], 1) if out_dir > 0 else
                          np.stack([-np.cos(np.pi - ang), np.sin(ang)], 1)),
                         (other, np.tile([0.0, 1.0], (b - a, 1)))):
        out[a:b, J[f"{s}_{mid}"]] = out[a:b, J[f"{s}_{root}"]] + 60 * direction
        out[a:b, J[f"{s}_{end}"]] = out[a:b, J[f"{s}_{mid}"]] + 55 * direction
    return out


@pytest.mark.parametrize("group,joints", [("arm", ("shoulder", "elbow", "wrist")), ("leg", ("hip", "knee", "ankle"))])
def test_swapped_limbs_are_named(group, joints):
    ref = one_sided(dancer(), joints, "r", 100, 200)  # the reference does this move with its right limb
    comp = swap_sides_of(ref, joints, 100, 200)  # the dancer with the left
    decision, segs, seg_expl, overall = analyse(ref, comp)
    assert not decision.mirrored
    found = reasons_in(segs, seg_expl, 110, 190)
    swaps = [r for r in found if r.kind == "side_swap"]
    assert swaps and {r.evidence["group"] for r in swaps} == {group}, [r.title for r in found]
    assert swaps[0].title == f"{group.capitalize()}s swapped" and swaps[0].severity == "major"
    assert swaps[0].evidence["err_swapped_deg"] < swaps[0].evidence["err_deg"]
    assert (swaps[0].evidence["expected_side"], swaps[0].evidence["used_side"]) == ("right", "left")
    assert not any(r.kind == "mirroring" for r in found)
    assert any(r.kind == "side_swap" and r.evidence["group"] == group for r in overall.reasons)


def test_frozen_arms_are_reported_as_missing_movement():
    ref = dancer()
    comp = ref.copy()
    comp[100:200, :, :] = comp[100]  # holds one pose for 3.3 s
    _, segs, seg_expl, _ = analyse(ref, comp)
    found = reasons_in(segs, seg_expl, 110, 190)
    move = [r for r in found if r.kind == "movement"]
    assert move and move[0].evidence["speed_ratio"] < 0.15 and "barely move" in move[0].title


def test_whole_video_notes_are_not_repeated_per_moment():
    ref = dancer()
    _, segs, seg_expl, overall = analyse(ref, fold_arm(ref, "l", 100, 200), confidence=0.2)
    assert segs
    assert not [r for e in seg_expl for r in e.reasons if r.kind == "alignment_confidence"]
    assert any(r.kind == "alignment_confidence" for r in overall.reasons)


# ---- shape: feet together vs apart ---------------------------------------------------------------

def set_stance(pts, half_angle_deg, a, b):
    """Feet placed `half_angle_deg` either side of straight down from the middle of the hips
    (0 = feet together), knees halfway, so the angle between the legs is 2 x half_angle_deg."""
    out = pts.copy()
    th = np.radians(half_angle_deg)
    mid = (out[a:b, J["l_hip"]] + out[a:b, J["r_hip"]]) / 2
    for s, sign in (("l", 1.0), ("r", -1.0)):  # dancer's left on screen right
        out[a:b, J[f"{s}_ankle"]] = mid + 160 * np.array([sign * np.sin(th), np.cos(th)])
        out[a:b, J[f"{s}_knee"]] = (out[a:b, J[f"{s}_hip"]] + out[a:b, J[f"{s}_ankle"]]) / 2
    return out


@pytest.mark.parametrize("ref_half,comp_half,title", [(1, 14, "Bring your feet together"),
                                                      (14, 1, "Step your feet apart")])
def test_feet_together_vs_apart_is_flagged_and_named(ref_half, comp_half, title):
    base = set_stance(dancer(), ref_half, 0, T)
    ref, comp = base, set_stance(base, comp_half, 100, 200)
    _, segs, seg_expl, _ = analyse(ref, comp)
    found = reasons_in(segs, seg_expl, 110, 190)
    shape = [r for r in found if r.kind == "shape"]
    assert shape and shape[0].title == title and shape[0].severity == "major", [r.title for r in found]
    assert abs(shape[0].evidence["yours"] - 2 * comp_half) <= 3


def test_stance_is_seen_with_one_leg_untracked():
    ref = set_stance(dancer(), 1, 0, T)
    ref[:, [J["r_knee"]]] = np.nan  # baggy trousers: knee lost, ankles still found
    comp = set_stance(ref, 14, 100, 200)
    comp[:, J["r_knee"]] = comp[:, J["r_hip"]] + (comp[:, J["r_ankle"]] - comp[:, J["r_hip"]]) / 2
    _, segs, seg_expl, _ = analyse(ref, comp)
    assert any(r.kind == "shape" for r in reasons_in(segs, seg_expl, 110, 190))


def test_same_stance_mirrored_is_not_a_shape_problem():
    ref = set_stance(dancer(), 12, 0, T)
    decision, segs, seg_expl, _ = analyse(ref, mirror(ref))
    assert decision.mirrored and not [r for e in seg_expl for r in e.reasons if r.kind == "shape"]


def hands_meet(pts, a, b):
    """Both wrists brought to the middle of the chest (elbows out), like a clap."""
    out = pts.copy()
    chest = (out[a:b, J["l_shoulder"]] + out[a:b, J["r_shoulder"]]) / 2 + [0, 40]
    for s, sign in (("l", 1.0), ("r", -1.0)):
        out[a:b, J[f"{s}_wrist"]] = chest + [sign * 5, 0]
        out[a:b, J[f"{s}_elbow"]] = (out[a:b, J[f"{s}_shoulder"]] + out[a:b, J[f"{s}_wrist"]]) / 2 + [sign * 35, 20]
    return out


def turn_side_on(pts, a, b):
    """Shoulders and hips narrowed to a third of their width: turned to the side."""
    out = pts.copy()
    for l, r in (("l_shoulder", "r_shoulder"), ("l_hip", "r_hip")):
        mid = (out[a:b, J[l]] + out[a:b, J[r]]) / 2
        for j in (l, r):
            out[a:b, J[j]] = mid + (out[a:b, J[j]] - mid) / 3
    return out


def test_hands_together_vs_apart_is_named():
    ref = hands_meet(dancer(), 100, 200)  # the reference claps here, the dancer doesn't
    _, segs, seg_expl, _ = analyse(ref, dancer())
    shape = [r for r in reasons_in(segs, seg_expl, 110, 190) if r.kind == "shape" and r.evidence["feature"] == "hands"]
    assert shape and shape[0].title == "Bring your hands together" and shape[0].evidence["reference_words"] == "together"


def test_turned_to_the_side_is_named():
    ref = dancer()
    comp = turn_side_on(ref, 100, 200)
    _, segs, seg_expl, _ = analyse(ref, comp)
    shape = [r for r in reasons_in(segs, seg_expl, 110, 190) if r.kind == "shape" and r.evidence["feature"] == "facing"]
    assert shape and shape[0].title == "Face the camera" and shape[0].evidence["yours_words"] == "side-on"


def test_shapes_alone_flag_a_moment():
    # Arms and legs moving exactly like the reference, only the feet are apart for 0.6 s.
    ref = set_stance(dancer(), 1, 0, T)
    comp = set_stance(ref, 9, 100, 118)
    _, segs, seg_expl, _ = analyse(ref, comp)
    assert any(r.kind == "shape" for r in reasons_in(segs, seg_expl, 100, 118))
