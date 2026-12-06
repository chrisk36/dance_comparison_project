"""Freestyle detection and exclusion on synthetic skeletons (no video / MediaPipe needed)."""
import numpy as np
import pytest

from dancecv.config import Params
from dancecv.contract import FreestyleMarks, Span
from dancecv.pipeline import analyse
from tests.test_explain import FPS, dancer

A, B = 120, 210  # a 3 s section in a 10 s clip


def run(ref, comp, marks=None, **params):
    return analyse(ref, comp, FPS, Params(**params), marks)


def freestyle_comp(ref, a=A, b=B, seed=7):
    """Follows the reference, except for an improvised section: energetic, clearly different arm work."""
    from dancecv.normalize import J

    comp = ref.copy()
    other = dancer(seed=seed)
    imp = other[a:b].copy()
    for sh, el, wr in (("l_shoulder", "l_elbow", "l_wrist"), ("r_shoulder", "r_elbow", "r_wrist")):
        # Rotate the whole arm ~100 degrees about the shoulder: different moves, same energy.
        c, s_ = np.cos(1.75), np.sin(1.75)
        rot = np.array([[c, -s_], [s_, c]])
        for j in (el, wr):
            imp[:, J[j]] = imp[:, J[sh]] + (imp[:, J[j]] - imp[:, J[sh]]) @ rot.T
    # Keep the hips where they were so only the dancing differs.
    comp[a:b] = imp - imp[:, 7:9].mean(axis=1, keepdims=True) + ref[a:b, 7:9].mean(axis=1, keepdims=True)
    return comp


def auto_spans(an):
    return [sp for sp in an.freestyle.spans if sp.source == "auto"]


def test_improvised_section_is_detected_and_left_out():
    ref = dancer()
    an = run(ref, freestyle_comp(ref))
    spans = auto_spans(an)
    assert len(spans) == 1 and spans[0].excluded
    sp = spans[0]
    assert sp.start == pytest.approx(A / FPS, abs=0.5) and sp.end == pytest.approx(B / FPS, abs=0.5)
    assert sp.evidence["best_aligned_score"] < 60 and sp.evidence["motion_ratio"] > 0.5
    # Left out: score near-perfect, nothing flagged inside, the "with freestyle" score is lower.
    assert an.overall > 95
    assert an.overall_with_freestyle < an.overall - 10
    assert not [g for g in an.segs if g.i0 < B and g.i1 > A]
    assert an.freestyle.mask[A + 15:B - 15].all()
    fs = [r for r in an.explanation.reasons if r.kind == "freestyle"]
    assert fs and fs[0].severity == "info" and "not scored" in fs[0].title
    # Frames left out are not reported as untracked.
    assert an.explanation.pose_coverage == 1.0


def test_standing_still_is_a_mistake_not_freestyle():
    ref = dancer()
    comp = ref.copy()
    comp[A:B] = ref[A]  # frozen
    an = run(ref, comp)
    assert not auto_spans(an)
    assert [g for g in an.segs if g.i0 < B and g.i1 > A]  # still flagged


def test_late_section_is_a_timing_mistake_not_freestyle():
    ref = dancer()
    comp = ref.copy()
    comp[A:B] = ref[A - 20:B - 20]  # same moves, 0.67 s late
    an = run(ref, comp)
    assert not auto_spans(an)


def test_short_burst_is_not_freestyle():
    ref = dancer()
    an = run(ref, freestyle_comp(ref, A, A + 30))  # 1 s
    assert not auto_spans(an)


def test_poor_performance_only_gets_suggestions():
    ref = dancer()
    comp = freestyle_comp(ref, 0, len(ref))  # a different dance throughout
    an = run(ref, comp)
    assert not an.freestyle.mask.any()
    assert an.overall_with_freestyle is None
    for sp in auto_spans(an):
        assert not sp.excluded and "not left out" in sp.note
    # The hard cap also stops auto-exclusion even with a lenient context requirement.
    an2 = run(ref, comp, freestyle_context_min=0.0)
    assert not an2.freestyle.mask.any()


def test_user_marked_span_is_left_out():
    ref = dancer()
    comp = ref.copy()
    comp[A:B] = ref[A]  # frozen: auto-detection would not call this freestyle
    marks = FreestyleMarks(marked=[Span(start=A / FPS, end=B / FPS)])
    an = run(ref, comp, marks)
    assert an.freestyle.mask[A:B].all()
    assert an.overall > 95
    assert not [g for g in an.segs if g.i0 < B and g.i1 > A]
    assert [sp.source for sp in an.freestyle.spans] == ["user"]
    assert "marked by you" in [r for r in an.explanation.reasons if r.kind == "freestyle"][0].detail


def test_rejected_auto_span_is_scored_again():
    ref = dancer()
    comp = freestyle_comp(ref)
    first = auto_spans(run(ref, comp))[0]
    marks = FreestyleMarks(rejected_auto=[Span(start=first.start, end=first.end)])
    an = run(ref, comp, marks)
    sp = auto_spans(an)[0]
    assert not sp.excluded and "keep scoring" in sp.note
    assert not an.freestyle.mask.any()
    assert an.overall < 90
    assert [g for g in an.segs if g.i0 < B and g.i1 > A]


def test_auto_detection_can_be_turned_off():
    ref = dancer()
    comp = freestyle_comp(ref)
    assert not run(ref, comp, FreestyleMarks(auto_detect=False)).freestyle.spans
    assert not run(ref, comp, freestyle_auto=False).freestyle.spans


def test_identical_has_no_freestyle():
    ref = dancer()
    an = run(ref, ref.copy())
    assert not an.freestyle.spans and an.overall_with_freestyle is None


def test_marking_one_section_does_not_flip_another():
    ref = dancer()
    comp = freestyle_comp(ref)  # improvised 120-210, detected and left out
    before = [sp for sp in auto_spans(run(ref, comp)) if sp.excluded]
    # Mark a well-danced section as freestyle too: the detection must stay excluded.
    an = run(ref, comp, FreestyleMarks(marked=[Span(start=0.5, end=3.5)]))
    after = [sp for sp in auto_spans(an) if sp.excluded]
    assert len(before) == len(after) == 1
    assert an.freestyle.mask[A + 15:B - 15].all() and an.freestyle.mask[20:100].all()
