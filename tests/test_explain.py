"""Explanations on synthetic skeletons with known faults (no video / MediaPipe needed)."""
import numpy as np
import pytest

from dancecv.config import Params
from dancecv.explain import Explainer, direction_word, frames_flagged_pct, limb_label
from dancecv.normalize import J, JOINT_NAMES, mirror
from dancecv.scoring import score_with_mirroring
from dancecv.segments import RawSegment, find_segments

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
    params = params or Params()
    decision = score_with_mirroring(ref, comp, FPS, params)
    segs, _ = find_segments(decision.series.score, decision.series.part_scores, FPS, params)
    ex = Explainer(ref, comp, decision, FPS, params, confidence)
    seg_expl = [ex.segment(g) for g in segs]
    overall = ex.overall(seg_expl, frames_flagged_pct(decision.series.score, segs), decision.series.mean())
    return decision, segs, seg_expl, overall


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


def test_global_offset_leads_the_summary():
    ref = dancer()
    comp = np.full_like(ref, np.nan)
    comp[21:] = ref[:-21]  # whole video 0.7 s late
    _, _, _, overall = analyse(ref, comp)
    assert overall.reasons[0].kind == "timing" and "Whole video late" in overall.reasons[0].title
    assert "whole video late" in overall.summary
    assert not [r for r in overall.reasons if r.kind == "limbs" and r.severity == "major"]


def test_helpers():
    assert limb_label("l_forearm") == "left forearm"
    assert limb_label("shoulder_line") == "shoulder line"
    assert direction_word(np.array([0.0, -1.0])) == "up"  # image y points down
    assert direction_word(np.array([-1.0, 1.0])) == "down-left"
    assert direction_word(np.array([np.nan, 1.0])) is None
