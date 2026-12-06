"""Coaching facts, the grounding check, and the Claude call (mocked: no network, no API key needed)."""
import json
from types import SimpleNamespace

import anthropic
import httpx2
import numpy as np
import pytest

from dancecv import coach as coach_mod
from dancecv.coach import Advice, Tip, coach, grounding_problem, rule_advice
from dancecv.config import Params
from dancecv.contract import Alignment, Media
from dancecv.facts import build as build_facts
from dancecv.normalize import J, mirror
from dancecv.pipeline import analyse, build_results, poses_dict
from tests.test_explain import FPS, dancer

A, B = 100, 200


def make_case(ref, comp):
    params = Params()
    a = analyse(ref, comp, FPS, params)
    al = Alignment(reference_video="ref.mp4", comparison_video="comp.mp4", offset_seconds=0.0,
                   overlap_start_ref=0.0, overlap_end_ref=len(ref) / FPS, reference_fps=FPS,
                   comparison_fps=FPS, alignment_confidence=1.0)
    results = build_results(a, al, Media(reference_trimmed="r.mp4", comparison_trimmed="c.mp4"), params, FPS)
    return results, poses_dict(ref, comp, (400, 600), (400, 600), FPS, a.decision.mirrored)


def bent_arms(pts, sides=("l",), a=A, b=B):
    """A clear arm mistake: upper arm dropped to the side, forearm folded up (elbow ~35 degrees)."""
    out = pts.copy()
    for s in sides:
        sh, el, wr = J[f"{s}_shoulder"], J[f"{s}_elbow"], J[f"{s}_wrist"]
        out[a:b, el] = out[a:b, sh] + [0, 60]
        out[a:b, wr] = out[a:b, el] + 55 * np.array([np.sin(0.6), -np.cos(0.6)]) * ([1, 1] if s == "r" else [-1, 1])
    return out


def facts_of(results, poses):
    return build_facts(results, poses)


# ------------------------------------------------------------------------------------- facts
def test_identical_has_no_moment_facts():
    ref = dancer()
    sheet = facts_of(*make_case(ref, ref.copy()))
    assert sheet.moments == []
    assert [f.id for f in sheet.overall] == ["overall.score"]


def test_bent_elbows_are_measured_with_the_right_side():
    ref = dancer()
    sheet = facts_of(*make_case(ref, bent_arms(ref, ("l", "r"))))
    elbows = [f for m in sheet.moments for f in m.facts if f.kind == "joint_angle" and f.values["joint"] == "elbow"]
    assert {f.values["side"] for f in elbows} == {"left", "right"}
    assert all(f.values["yours_is"] == "more bent" and f.values["yours_deg"] < f.values["reference_deg"]
               for f in elbows)


def test_mirrored_dancer_gets_their_own_side():
    ref = dancer()
    # Danced mirrored; the dancer's own right side (matched with the reference's left) is wrong:
    # right arm folded and right knee bent up.
    comp = bent_arms(mirror(ref), ("r",))
    comp[A:B, J["r_knee"]] = comp[A:B, J["r_hip"]] + [-40, -10]
    comp[A:B, J["r_ankle"]] = comp[A:B, J["r_knee"]] + [0, 80]
    results, poses = make_case(ref, comp)
    assert results.mirrored.global_ and results.segments
    sheet = facts_of(results, poses)
    sided = [f for m in sheet.moments for f in m.facts if f.kind in ("joint_angle", "limb_height")]
    assert sided and {f.values["side"] for f in sided} == {"right"}
    assert any(f.id == "overall.mirrored" for f in sheet.overall)


def test_low_hand_is_measured():
    ref = dancer()
    comp = ref.copy()
    # Both arms hang straight down instead of following the choreography.
    for s in ("l", "r"):
        comp[A:B, J[f"{s}_elbow"]] = comp[A:B, J[f"{s}_shoulder"]] + [0, 60]
        comp[A:B, J[f"{s}_wrist"]] = comp[A:B, J[f"{s}_elbow"]] + [0, 55]
    sheet = facts_of(*make_case(ref, comp))
    hands = [f for m in sheet.moments for f in m.facts if f.kind == "limb_height" and f.values["part"] == "hand"]
    assert hands and all(f.values["yours_is"] == "lower" for f in hands)


def test_timing_moment_gets_only_the_cause():
    ref = dancer()
    comp = ref.copy()
    comp[100:220] = ref[85:205]  # 0.5 s late
    sheet = facts_of(*make_case(ref, comp))
    late = [m for m in sheet.moments if any(f.kind == "timing" for f in m.facts)]
    assert late
    for m in late:
        # Only causes (and caveats): body details would compare two different moves.
        assert {f.kind for f in m.facts} <= {"timing", "mirroring", "tracking"}
        assert next(f for f in m.facts if f.kind == "timing").values["direction"] == "late"


# ------------------------------------------------------------------------------------- grounding
@pytest.fixture
def sheet():
    ref = dancer()
    return facts_of(*make_case(ref, bent_arms(ref, ("l", "r"))))


def test_grounding_check(sheet):
    facts = {f.id: f for f in sheet.all_facts()}
    f = next(f for f in sheet.moments[0].facts if f.kind == "joint_angle")
    deg = f.values["yours_deg"]
    m = sheet.moments[0].moment
    assert grounding_problem(Tip(text=f"Straighten it: it's at {deg}°.", fact_ids=[f.id]), facts, m) is None
    assert grounding_problem(Tip(text="Straighten it over two counts, or 8.", fact_ids=[f.id]), facts, m) is None
    assert "not in the cited facts" in grounding_problem(Tip(text="It's at 137°.", fact_ids=[f.id]), facts, m)
    assert grounding_problem(Tip(text="Straighten it.", fact_ids=["m9.made_up"]), facts, m) == "cites no known fact"
    assert grounding_problem(Tip(text="Straighten it.", fact_ids=[f.id]), facts, m + 1) == \
        "cites a fact from another moment"


def test_rule_advice_is_always_grounded(sheet):
    facts = {f.id: f for f in sheet.all_facts()}
    adv = rule_advice(sheet)
    assert len(adv.moments) == len(sheet.moments)
    for m in adv.moments:
        for t in m.tips:
            if t.fact_ids:
                assert grounding_problem(t, facts, m.moment) is None, t.text
    for t in adv.priorities:
        assert grounding_problem(t, facts, None) is None, t.text


# ------------------------------------------------------------------------------------- Claude (mocked)
class FakeClient:
    def __init__(self, reply=None, stop_reason="end_turn", error=None):
        self.calls, self.reply, self.stop_reason, self.error = [], reply, stop_reason, error
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text=json.dumps(self.reply))])


def good_reply(sheet):
    moments = []
    for m in sheet.moments:
        f = m.facts[0]
        # A grounded reply gives every listed problem (shape, movement, timing...) its own tip.
        problems = [{"text": "Match the reference's shape and energy here.", "fact_ids": [p.id]}
                    for p in m.facts if p.kind in coach_mod.PROBLEM_KINDS and p is not f]
        moments.append({"moment": m.moment, "headline": "Arms too bent",
                        "tips": [{"text": "Reach longer through the arm, as if pushing the wall away.",
                                  "fact_ids": [f.id]}] + problems})
    first = sheet.moments[0].facts[0]
    return {"summary": "Good energy. Open up the arms.",
            "priorities": [{"text": "Keep the elbows long through the arm moves.", "fact_ids": [first.id]}],
            "moments": moments}


def test_claude_advice_is_used_when_grounded(sheet):
    ref = dancer()
    results, poses = make_case(ref, bent_arms(ref, ("l", "r")))
    client = FakeClient(good_reply(sheet))
    c = coach(results, poses, use_llm=True, client=client)
    assert c.source == "claude" and c.model == coach_mod.MODEL and not c.rejected
    assert c.moments[0].headline == "Arms too bent"
    kw = client.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["output_config"]["effort"] == "medium"
    prompt = kw["messages"][0]["content"]
    assert sheet.moments[0].facts[0].id in prompt and "Measured facts" in prompt


def test_ungrounded_claude_tips_are_replaced(sheet):
    ref = dancer()
    results, poses = make_case(ref, bent_arms(ref, ("l", "r")))
    reply = good_reply(sheet)
    reply["moments"][0]["tips"] = [{"text": "Your elbow is at 12.5° - fix it.", "fact_ids": [sheet.moments[0].facts[0].id]}]
    reply["summary"] = "You scored 99 on arms."  # number not in any fact
    c = coach(results, poses, use_llm=True, client=FakeClient(reply))
    assert c.source == "claude+rules"
    assert {r["where"] for r in c.rejected} == {"moment 1", "summary"}
    rules = rule_advice(c.facts)
    assert c.moments[0] == rules.moments[0] and c.summary == rules.summary


@pytest.mark.parametrize("client, note", [
    (FakeClient(stop_reason="refusal"), "declined"),
    (FakeClient({"summary": "x"}), "expected format"),
    (FakeClient(stop_reason="max_tokens"), "cut off"),
    (FakeClient(error=anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))),
     "Could not reach"),
    (FakeClient(error=TypeError("Could not resolve authentication method. Expected one of api_key, ...")),
     "No Claude API credentials"),
])
def test_failures_fall_back_to_rules(client, note):
    ref = dancer()
    results, poses = make_case(ref, bent_arms(ref, ("l", "r")))
    c = coach(results, poses, use_llm=True, client=client)
    assert c.source == "rules" and c.model is None
    assert any(note in n for n in c.notes)
    assert c.moments == rule_advice(c.facts).moments


def test_llm_can_be_turned_off(monkeypatch):
    ref = dancer()
    results, poses = make_case(ref, bent_arms(ref, ("l", "r")))
    client = FakeClient()
    monkeypatch.setenv("DANCECV_COACH_LLM", "0")
    c = coach(results, poses, client=client)
    assert c.source == "rules" and client.calls == []


def test_nothing_to_coach_skips_claude():
    ref = dancer()
    results, poses = make_case(ref, ref.copy())
    client = FakeClient()
    c = coach(results, poses, use_llm=True, client=client)
    assert client.calls == [] and c.moments == [] and "Nothing was flagged" in c.summary


# ------------------------------------------------------------------------------------- regressions
def test_moment_times_shown_to_claude_count_as_grounded(sheet):
    m = sheet.moments[0]
    start = round(m.start, 1)
    reply = good_reply(sheet)
    reply["moments"][0]["tips"][0] = {"text": f"Right from {start:.1f} s, keep the elbows long.",
                                      "fact_ids": [m.facts[0].id]}
    reply["summary"] = f"Watch the moment at {start:.1f} s first."
    adv, rejected, used_rules = coach_mod.ground(Advice.model_validate(reply), sheet, rule_advice(sheet))
    assert not rejected and not used_rules
    # Another moment's time is still not grounded for this moment's tips.
    facts = {f.id: f for f in sheet.all_facts()}
    assert grounding_problem(Tip(text="From 99.9 s on.", fact_ids=[m.facts[0].id]), facts, m.moment,
                             (start,)) is not None


def test_ungrounded_headline_is_replaced(sheet):
    reply = good_reply(sheet)
    reply["moments"][0]["headline"] = "Elbow 99 degrees too bent"
    adv, rejected, used_rules = coach_mod.ground(Advice.model_validate(reply), sheet, rule_advice(sheet))
    assert used_rules and rejected[0]["where"] == "moment 1 headline"
    assert adv.moments[0].headline == rule_advice(sheet).moments[0].headline
    assert adv.moments[0].tips[0].text == reply["moments"][0]["tips"][0]["text"]  # tips kept


def test_directions_are_in_the_dancers_body_frame():
    from dancecv.facts import body_direction
    # Facing the camera, unmirrored: screen-right is the dancer's own left.
    assert body_direction("right", False) == "out to your left"
    assert body_direction("up-left", False) == "up and to your right"
    # Mirrored (scored in the flipped view): screen-right is the dancer's own right.
    assert body_direction("right", True) == "out to your right"
    assert body_direction("down", True) == "straight down"
    # End to end (unmirrored): the folded right forearm points up-right on screen, which for a dancer
    # facing the camera is up and to their own LEFT; the reference's points screen-left = their right.
    ref = dancer()
    sheet = facts_of(*make_case(ref, bent_arms(ref, ("l", "r"))))
    d = next(f for m in sheet.moments for f in m.facts if f.id.endswith("direction.r_forearm"))
    assert d.values["yours_on_screen"] == "up-right" and d.values["yours"] == "up and to your left"
    assert d.values["reference_on_screen"] == "left" and d.values["reference"] == "out to your right"
    tip = next(t for t in rule_advice(sheet).moments[0].tips + [coach_mod._rule_tip(d)] if "Point" in t.text)
    assert tip.text.startswith("Point your right forearm out to your right")


def test_mirrored_dancer_tracking_note_names_their_own_limb():
    from dancecv.explain import Explainer
    from dancecv.scoring import score_with_mirroring
    from dancecv.segments import RawSegment

    ref = dancer()
    comp = mirror(ref)  # danced mirrored
    comp[A:B, J["r_elbow"]] = np.nan  # the dancer's own right elbow is hidden
    params = Params()
    decision = score_with_mirroring(ref, comp, 30.0, params)
    assert decision.mirrored
    e = Explainer(ref, comp, decision, 30.0, params, 1.0).segment(RawSegment(A, B, 50.0, 0.2, "medium", []))
    vis = next(r for r in e.reasons if r.kind == "pose_visibility")
    assert vis.detail.startswith("Your right ") and vis.evidence["video"] == "yours"


def test_timing_and_body_problems_are_both_coached():
    from tests.test_explain import fold_arm
    ref = dancer()
    comp = ref.copy()
    comp[100:220] = ref[115:235]  # early...
    comp = fold_arm(comp, "l", 100, 220)  # ...and a folded left arm
    results, poses = make_case(ref, comp)
    sheet = facts_of(results, poses)
    m = next(m for m in sheet.moments if any(f.kind == "timing" for f in m.facts))
    kinds = {f.kind for f in m.facts}
    assert "timing" in kinds and kinds & {"joint_angle", "limb_height", "direction"}, kinds
    advice = rule_advice(sheet).moments[0]
    assert "timing" in advice.headline.lower() and " · " in advice.headline
    assert len({t.fact_ids[0].split(".")[1] for t in advice.tips}) >= 2  # tips on more than one problem


def test_swapped_arms_get_a_which_arm_tip():
    from tests.test_explain import one_sided, swap_sides_of
    chain = ("shoulder", "elbow", "wrist")
    ref = one_sided(dancer(), chain, "r", A, B)
    results, poses = make_case(ref, swap_sides_of(ref, chain, A, B))
    sheet = facts_of(results, poses)
    swap = [f for m in sheet.moments for f in m.facts if f.kind == "side_swap"]
    assert swap and swap[0].values["expected_side"] == "right"
    # No per-side elbow/hand numbers for the swapped arms: they would compare the wrong limbs.
    assert not [f for m in sheet.moments for f in m.facts if f.kind in ("joint_angle", "limb_height")
                and f.values.get("joint", f.values.get("part")) in ("elbow", "hand")]
    tips = [t.text for m in rule_advice(sheet).moments for t in m.tips]
    assert any(t.startswith("Use your right arm for this move, not your left") for t in tips)
    facts = {f.id: f for f in sheet.all_facts()}
    for m in rule_advice(sheet).moments:
        for t in m.tips:
            assert grounding_problem(t, facts, m.moment) is None, t.text


def test_whole_video_shift_is_one_overall_fact():
    ref = dancer()
    comp = np.full_like(ref, np.nan)
    comp[21:] = ref[:-21]
    results, poses = make_case(ref, comp)
    assert results.global_shift_s == pytest.approx(0.7) and results.overall_score > 95
    assert results.overall_score_as_recorded < results.overall_score and results.segments == []
    sheet = facts_of(results, poses)
    assert any(f.id == "overall.offset" for f in sheet.overall)


def test_feet_apart_gets_a_stance_tip():
    from tests.test_explain import set_stance
    ref = set_stance(dancer(), 1, 0, len(dancer()))
    results, poses = make_case(ref, set_stance(ref, 14, A, B))
    sheet = facts_of(results, poses)
    tips = [t.text for m in rule_advice(sheet).moments for t in m.tips]
    assert any(t.startswith("Bring your feet together here") for t in tips), tips
    facts = {f.id: f for f in sheet.all_facts()}
    for m in rule_advice(sheet).moments:
        for t in m.tips:
            assert grounding_problem(t, facts, m.moment) is None, t.text


def test_problems_claude_skips_are_filled_from_rules(sheet):
    reply = good_reply(sheet)
    for m in reply["moments"]:
        m["tips"] = m["tips"][:1]  # only the elbow tip: the listed problems are left out
    adv, _, used_rules = coach_mod.ground(Advice.model_validate(reply), sheet, rule_advice(sheet))
    problems = {f.id for m in sheet.moments for f in m.facts if f.kind in coach_mod.PROBLEM_KINDS}
    assert problems and used_rules
    assert problems <= {i for m in adv.moments for t in m.tips for i in t.fact_ids}
