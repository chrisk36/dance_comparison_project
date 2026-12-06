"""Stage VI coaching: turn the measured facts (dancecv.facts) into grounded advice.

Claude writes the advice from the fact sheet alone, as structured JSON in which every tip cites the
ids of the facts it relies on. The output is then checked before anyone sees it:

  * a tip citing no known fact, or a fact from another moment, is dropped;
  * a tip containing a number that doesn't appear in the facts it cites is dropped
    (small counts 1-8, as in "two counts" or "an 8-count", are allowed);
  * a moment left without tips gets rule-based tips built directly from its facts.

Without Claude (no credentials, DANCECV_COACH_LLM=0, an API error, a refusal or a truncated reply)
the same facts produce rule-based advice, so coaching always works and never invents anything.

Environment:
  DANCECV_COACH_LLM=0        rule-based only
  DANCECV_COACH_MODEL=...    Claude model id (default claude-opus-5-5)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from dancecv.contract import Results
from dancecv.facts import Fact, FactSheet, build as build_facts

MODEL = os.environ.get("DANCECV_COACH_MODEL", "claude-opus-5-5")
MAX_TIPS = 3
MAX_MOMENT_TIPS = 5  # a moment with several listed problems gets a tip for each
# Fact kinds that come straight from a moment's listed problems (explain.Explainer.segment).
PROBLEM_KINDS = ("timing", "mirroring", "side_swap", "movement", "shape")
SMALL_COUNTS = set(range(1, 9))


class Tip(BaseModel):
    text: str
    fact_ids: list[str]


class MomentAdvice(BaseModel):
    moment: int
    headline: str
    tips: list[Tip]


class Advice(BaseModel):
    """What Claude returns (also the shape of the rule-based advice)."""
    summary: str
    priorities: list[Tip]
    moments: list[MomentAdvice]


class Coaching(Advice):
    source: Literal["claude", "rules", "claude+rules"]
    model: Optional[str] = None
    generated: str
    facts_hash: str
    facts: FactSheet
    notes: list[str] = Field(default_factory=list)  # e.g. why rules were used
    rejected: list[dict] = Field(default_factory=list)  # tips dropped by the grounding check


# The schema handed to structured outputs (strict: every object closed, every field required).
def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_TIP = _obj({"text": {"type": "string"}, "fact_ids": {"type": "array", "items": {"type": "string"}}})
ADVICE_SCHEMA = _obj({
    "summary": {"type": "string"},
    "priorities": {"type": "array", "items": _TIP},
    "moments": {"type": "array", "items": _obj({
        "moment": {"type": "integer"},
        "headline": {"type": "string"},
        "tips": {"type": "array", "items": _TIP},
    })},
})

SYSTEM = """You are a dance coach giving feedback on a dancer's cover of a reference choreography. \
An analysis tool compared the two videos pose by pose and measured the facts you are given; you do not \
see the videos.

How to write the feedback:
- Base every tip only on the facts provided, and list the ids of the facts it relies on in fact_ids. \
Do not add observations the facts don't state (nothing about footwork, expression, style, music, effort \
or injury unless a fact says so).
- Any number you write must appear in a fact you cite. Prefer words to numbers; use at most one number \
per tip, and only when it helps (for example how late the dancer is).
- Talk to the dancer as "you". Each tip says what to change and gives a concrete body cue for doing it, \
in one or two short sentences.
- Fix causes before details: if a moment has a timing or mirroring fact, its first tip is about that.
- Facts marked caveat limit certainty. If a tip relies on a limb with a tracking caveat, say the \
reading may be off and cite the caveat.
- Left and right in the facts are already the dancer's own sides. Keep them exactly as written.
- priorities: up to 3 changes that would help the whole performance most. Prefer recurring patterns and \
overall timing over one-off moments.
- moments: one entry for every flagged moment listed, with a headline of at most 8 words and 1 to 5 tips. \
Facts of kind timing, mirroring, side_swap, movement and shape are the moment's listed problems: give each \
one its own tip, then add body details if there is room.
- summary: one short sentence (under 25 words), encouraging and honest, about the performance as a whole. Do not
  repeat the priorities: they are shown right below it."""


# ------------------------------------------------------------------------------------- several dancers
class Pairing(BaseModel):
    """Which dancers the facts compare, when a video has several (numbers are 1-based, as the UI shows them)."""

    reference: int
    comparison: int
    n_reference: int
    n_comparison: int


def pairing_note(p: Optional[Pairing]) -> Optional[str]:
    """What the coach is told about the pairing; None for one dancer per video (nothing to say)."""
    if p is None or (p.n_reference == 1 and p.n_comparison == 1):
        return None
    ref = f"reference dancer {p.reference} of {p.n_reference}" if p.n_reference > 1 else "the reference dancer"
    comp = f"dancer {p.comparison} of {p.n_comparison} in the cover video" if p.n_comparison > 1 else "the dancer in the cover video"
    return (f"Context: several people dance in these videos. These facts compare one pair: {ref} and the dancer you are "
            f"coaching, {comp}. The other dancers are scored separately and are not covered by these facts: do not "
            "comment on them or on who is better, and if asked about another dancer, say they have their own "
            "comparison the dancer can pick in the player. Talk to the dancer as \"you\" and don't mention dancer numbers.")


# ------------------------------------------------------------------------------------- grounding
_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?")


def _numbers(text: str) -> list[float]:
    return [float(m.group()) for m in _NUM.finditer(text.replace("−", "-"))]


def grounding_problem(tip: Tip, facts: dict[str, Fact], moment: Optional[int],
                      extra_numbers: tuple[float, ...] = ()) -> Optional[str]:
    """Why a tip isn't grounded in the facts it cites, or None if it is.

    extra_numbers: other numbers the model was shown for this context (the moment's time span).
    """
    cited = [facts[i] for i in tip.fact_ids if i in facts]
    if not cited:
        return "cites no known fact"
    if moment is not None and any(f.moment not in (None, moment) for f in cited):
        return "cites a fact from another moment"
    allowed = [abs(x) for f in cited for x in _numbers(f.text)] + [abs(x) for x in extra_numbers]
    for x in _numbers(tip.text):
        if abs(x) in SMALL_COUNTS and float(x).is_integer():
            continue
        if not any(abs(abs(x) - a) <= 0.011 for a in allowed):
            return f"number {x:g} is not in the cited facts"
    return None


# ------------------------------------------------------------------------------------- rule-based
def _rule_tip(f: Fact) -> Optional[Tip]:
    v = f.values
    if f.id == "overall.offset":
        sh = abs(v.get("shift_s", 0))
        text = (f"Your whole performance is offset by about {sh:.2f} s. Check that the video is synced to the "
                f"music; if it is, start every move on the beat rather than ahead or behind it.")
    elif f.kind == "timing" and "shift_s" in v:
        later = v["direction"] == "early"
        text = (f"Come in later here: you are about {v['shift_s']:.2f} s early. Hold the previous position until "
                f"the beat lands, then move." if later else
                f"Start this move sooner: you are about {v['shift_s']:.2f} s late. Anticipate the beat and "
                f"be in position as it lands.")
    elif f.kind == "timing" and "lag_s" in v:
        text = f"Tighten your timing here: you are at least {v['lag_s']:.2f} s {v['direction']}."
    elif f.kind == "side_swap":
        text = (f"Use your {v['expected_side']} {v['group']} for this move, not your {v['used_side']}: "
                f"your {v['group']}s are {v['err_deg']:.0f}° off as danced but within {v['err_swapped_deg']:.0f}° "
                f"when swapped.")
    elif f.kind == "shape":
        unit = {"deg": "°", "torso": " torso lengths", "pct": "%"}[v["unit"]]
        what = {"stance": "your legs open", "hands": "your hands are",
                "facing": "your shoulders are turned to the camera"}[v["feature"]]
        tail = " apart" if v["feature"] == "hands" else ""
        text = (f"{v['fix']} here: {what} {v['yours']}{unit}{tail} against the reference's {v['reference']}{unit} "
                f"(reference {v['reference_words']}, yours {v['yours_words']}).")
    elif f.kind == "movement":
        text = (f"Don't hold still here: your {v['group']} move at {v['speed_ratio_pct']}% of the reference's "
                f"speed. Find the move you're missing and dance it fully." if v["yours_is"] == "less" else
                f"Keep your {v['group']} quieter here: they move at {v['speed_ratio_pct']}% of the reference's "
                f"speed, with motion the reference doesn't have.")
    elif f.kind == "mirroring" and f.moment is not None:
        text = "Check your sides here: this part matches better the other way round, so you may have switched sides."
    elif f.kind == "joint_angle":
        bend = v["yours_is"] == "straighter"
        text = (f"{'Bend' if bend else 'Straighten'} your {v['side']} {v['joint']} more: it averages "
                f"{v['yours_deg']}° here, the reference's {v['reference_deg']}° (180° is straight).")
    elif f.kind == "limb_height":
        lower = v["yours_is"] == "lower"
        verb = f"{'Lift' if lower else 'Keep'} your {v['side']} {v['part']} {'higher' if lower else 'lower'}"
        if v["reference_words"] != v["yours_words"]:
            text = f"{verb}: the reference's peaks {v['reference_words']}, yours {v['yours_words']}."
        else:  # same landmark band: give the measured difference instead
            where = "shoulders" if v["part"] == "hand" else "hips"
            text = (f"{verb}: both peak {v['yours_words']}, but yours at {v['yours_peak']:+.1f} torso lengths from "
                    f"the {where} against the reference's {v['reference_peak']:+.1f}.")
    elif f.kind == "sharpness" and f.moment is not None:
        text = (f"Hit the {v['group']} moves harder and faster: they move at {v['speed_ratio_pct']}% of the "
                f"reference's speed here." if v["yours_is"] == "softer" else
                f"Control the {v['group']} here: they move at {v['speed_ratio_pct']}% of the reference's speed, "
                f"so match its pace instead of overshooting.")
    elif f.kind == "sharpness":
        text = (f"Put more snap into your {v['group']}: overall they move at {v['speed_ratio_pct']}% of the "
                f"reference's speed." if v["yours_is"] == "softer" else
                f"Rein in your {v['group']}: overall they move at {v['speed_ratio_pct']}% of the reference's "
                f"speed. Hit each position and hold it like the reference.")
    elif f.kind == "range":
        text = f"Make your arm movements bigger: they cover about {v['range_ratio_pct']}% of the reference's range."
    elif f.kind == "direction":
        text = f"Point your {v['limb']} {v['reference']}, like the reference; yours points {v['yours']}."
    elif f.kind == "tracking":
        text = "Part of your body wasn't tracked well here, so treat the readings for this moment with care."
    elif f.kind == "pattern" and "kind" in v:
        body, how, n, of = v["body"], v["how"], len(v["moments"]), v["of"]
        where = f"in {n} of {of} flagged moments"
        text = {
            "joint_angle": f"{'Straighten' if how == 'more bent' else 'Bend'} your {body} more: it is {how} "
                           f"than the reference's {where}.",
            "limb_height": f"{'Lift' if how == 'lower' else 'Keep'} your {body} {'higher' if how == 'lower' else 'lower'}: "
                           f"it is {how} than the reference's {where}.",
            "sharpness": (f"Hit your {body} moves harder: they are softer than the reference's {where}."
                          if how == "softer" else
                          f"Control your {body}: they move faster than the reference's {where}; hit each "
                          f"position and hold it."),
            "range": f"Make your arm movements bigger: they are smaller than the reference's {where}.",
        }[v["kind"]]
    elif f.kind == "pattern":
        text = f"{f.text} Watch those moments side by side and match the reference's timing."
    else:
        return None
    return Tip(text=text, fact_ids=[f.id])


def _headline(m) -> str:
    """Name every kind of problem in the moment, most important first: 'Timing and elbow'."""
    names = []
    for f in m.facts:  # sorted by importance
        if f.caveat:
            continue
        name = {"timing": "timing", "mirroring": "sides switched", "side_swap": f"{f.values.get('group')}s swapped",
                "movement": f"{f.values.get('group')} movement", "shape": f.values.get("feature")}.get(f.kind) \
            or f.values.get("joint") or f.values.get("part") or f.values.get("group") or ""
        if name and name not in names:
            names.append(name)
    if not names:
        return "Small differences across the body"
    head = " · ".join(names[:3])
    return head[:1].upper() + head[1:]


def rule_advice(sheet: FactSheet) -> Advice:
    moments = []
    for m in sheet.moments:
        # Every problem the moment lists gets a tip (timing, shapes, swaps, sides, movement), then one
        # body detail per kind (elbow, hand height...), then the rest by importance.
        main = [f for f in m.facts if not f.caveat]
        listed = [f for f in main if f.kind in PROBLEM_KINDS]
        seen: set[str] = set()
        firsts = [f for f in main if f not in listed and not (f.kind in seen or seen.add(f.kind))]
        ordered = listed + firsts + [f for f in main if f not in listed and f not in firsts]
        cap = min(MAX_MOMENT_TIPS, max(MAX_TIPS, len(listed) + 1))
        tips = [t for f in ordered if (t := _rule_tip(f))][:cap]
        caveats = [t for f in m.facts if f.caveat and (t := _rule_tip(f))]
        if caveats and len(tips) < MAX_TIPS:
            tips.append(caveats[0])
        if not tips:
            tips = [Tip(text="This moment differs from the reference only slightly across the body; watch it side "
                             "by side and copy the shapes.", fact_ids=[])]
        moments.append(MomentAdvice(moment=m.moment, headline=_headline(m), tips=tips))
    pri_facts = [f for f in sheet.overall
                 if not f.caveat and f.kind in ("timing", "pattern", "sharpness")][:MAX_TIPS]
    priorities = [t for f in pri_facts if (t := _rule_tip(f))]
    score = next((f for f in sheet.overall if f.id == "overall.score"), None)
    if score and not sheet.moments:
        summary = f"{score.text} Nothing was flagged: keep it up."
    elif priorities:  # the priorities are listed right under the summary: don't repeat them
        summary = f"{score.text + ' ' if score else ''}Start with the first tip below."
    else:
        summary = f"{score.text + ' ' if score else ''}Work through the flagged moments below one at a time."
    return Advice(summary=summary, priorities=priorities, moments=moments)


# ------------------------------------------------------------------------------------- Claude
def _moment_times(m) -> tuple[float, float]:
    """A moment's time span exactly as the prompt shows it (one decimal)."""
    return round(m.start, 1), round(m.end, 1)


def _facts_prompt(sheet: FactSheet) -> str:
    def slim(f: Fact) -> dict:
        d = {"id": f.id, "kind": f.kind, "fact": f.text}
        if f.caveat:
            d["caveat"] = True
        return d
    return json.dumps({
        "performance": [slim(f) for f in sheet.overall],
        "flagged_moments": [{"moment": m.moment, "time": "{:.1f}-{:.1f} s".format(*_moment_times(m)),
                             "facts": [slim(f) for f in m.facts]} for m in sheet.moments],
    }, indent=1)


def _ask_claude(client, model: str, system, messages: list[dict], schema: dict, effort: str,
                fallback: str) -> tuple[Optional[str], list[str]]:
    """One structured-output request. Returns (JSON text or None, notes explaining a fallback).

    fallback completes the notes, e.g. "used rule-based coaching".
    """
    import anthropic

    if client is None:
        try:
            client = anthropic.Anthropic()
        except Exception as e:  # no credentials configured
            return None, [f"Claude unavailable ({type(e).__name__}); {fallback}."]
    try:
        resp = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            # If Claude declines, the API re-runs the request on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            system=system,
            messages=messages,
        )
    except TypeError as e:
        # The SDK raises this before sending anything when no credentials are configured at all.
        if "authentication" not in str(e).lower():
            raise
        return None, [f"No Claude API credentials are configured (set ANTHROPIC_API_KEY); {fallback}."]
    except anthropic.AuthenticationError:
        return None, [f"Claude API credentials were rejected; {fallback}."]
    except anthropic.RateLimitError:
        return None, [f"Claude API rate limit reached; {fallback}. Try again shortly."]
    except anthropic.APIStatusError as e:
        return None, [f"Claude API error {e.status_code}; {fallback}."]
    except anthropic.APIConnectionError:
        return None, [f"Could not reach the Claude API; {fallback}."]
    if resp.stop_reason == "refusal":
        return None, [f"Claude declined this request; {fallback}."]
    if resp.stop_reason == "max_tokens":
        return None, [f"Claude's reply was cut off; {fallback}."]
    return next((b.text for b in resp.content if b.type == "text"), ""), []


def claude_advice(sheet: FactSheet, client=None, model: str = MODEL,
                  pairing: Optional[Pairing] = None) -> tuple[Optional[Advice], list[str]]:
    """Ask Claude for advice. Returns (advice or None, notes explaining a fallback)."""
    fallback = "used rule-based coaching"
    note = pairing_note(pairing)
    text, notes = _ask_claude(client, model, SYSTEM,
                              [{"role": "user", "content": (note + "\n\n" if note else "")
                                + "Measured facts:\n" + _facts_prompt(sheet)}],
                              ADVICE_SCHEMA, "medium", fallback)
    if text is None:
        return None, notes
    try:
        return Advice.model_validate_json(text), []
    except ValidationError:
        return None, [f"Claude's reply did not match the expected format; {fallback}."]


def ground(advice: Advice, sheet: FactSheet, rules: Advice) -> tuple[Advice, list[dict], bool]:
    """Drop ungrounded tips; fill gaps from the rule-based advice. Returns (advice, rejected, used_rules)."""
    facts = {f.id: f for f in sheet.all_facts()}
    times = {m.moment: _moment_times(m) for m in sheet.moments}
    all_times = tuple(x for t in times.values() for x in t)
    rejected, used_rules = [], False

    def keep(tips: list[Tip], moment: Optional[int], where: str, limit: int = MAX_TIPS) -> list[Tip]:
        extra = times.get(moment, ()) if moment is not None else all_times
        out = []
        for t in tips:
            problem = grounding_problem(t, facts, moment, extra)
            if problem:
                rejected.append({"where": where, "text": t.text, "fact_ids": t.fact_ids, "reason": problem})
            else:
                out.append(Tip(text=t.text, fact_ids=[i for i in t.fact_ids if i in facts]))
        return out[:limit]

    priorities = keep(advice.priorities, None, "priorities")
    if not priorities and rules.priorities:
        priorities, used_rules = rules.priorities, True
    by_moment = {m.moment: m for m in advice.moments}
    moments = []
    for rm in rules.moments:
        m = by_moment.get(rm.moment)
        tips = keep(m.tips, rm.moment, f"moment {rm.moment}", MAX_MOMENT_TIPS) if m else []
        if tips:
            # Every listed problem gets advice: add the rule-based tip for any problem Claude skipped.
            cited = {i for t in tips for i in t.fact_ids}
            missing = [t for t in rm.tips if t.fact_ids and t.fact_ids[0] not in cited
                       and facts[t.fact_ids[0]].kind in PROBLEM_KINDS]
            if missing:
                tips = (tips + missing)[:MAX_MOMENT_TIPS]
                used_rules = True
        if not tips:
            moments.append(rm)
            used_rules = True
        else:
            # Headlines are held to the same rule: numbers only from this moment's facts and times.
            headline = m.headline.strip()
            mfacts = [f.id for f in facts.values() if f.moment in (None, rm.moment)]
            problem = grounding_problem(Tip(text=headline, fact_ids=mfacts), facts, rm.moment,
                                        times.get(rm.moment, ())) if headline else "empty"
            if problem:
                rejected.append({"where": f"moment {rm.moment} headline", "text": headline, "fact_ids": [],
                                 "reason": problem})
                headline, used_rules = rm.headline, True
            moments.append(MomentAdvice(moment=rm.moment, headline=headline, tips=tips))
    # The summary may draw on any fact, but its numbers must still come from the facts.
    summary = advice.summary.strip()
    problem = grounding_problem(Tip(text=summary, fact_ids=list(facts)), facts, None, all_times) if summary else "empty"
    if problem:
        rejected.append({"where": "summary", "text": summary, "fact_ids": [], "reason": problem})
        summary, used_rules = rules.summary, True
    return Advice(summary=summary, priorities=priorities, moments=moments), rejected, used_rules


# ------------------------------------------------------------------------------------- entry point
def facts_hash(sheet: FactSheet) -> str:
    return hashlib.sha1(sheet.model_dump_json().encode()).hexdigest()[:16]


def coach(results: Results, poses: dict, use_llm: Optional[bool] = None, client=None,
          model: str = MODEL, pairing: Optional[Pairing] = None) -> Coaching:
    sheet = build_facts(results, poses)
    rules = rule_advice(sheet)
    if use_llm is None:
        use_llm = os.environ.get("DANCECV_COACH_LLM", "1") != "0"
    notes: list[str] = []
    advice, rejected, source, used_model = rules, [], "rules", None
    if not use_llm:
        notes.append("Claude coaching is turned off (DANCECV_COACH_LLM=0); used rule-based coaching.")
    elif not sheet.moments and not [f for f in sheet.overall if f.kind != "score"]:
        notes.append("Nothing to coach: no flagged moments.")
    else:
        llm, notes = claude_advice(sheet, client=client, model=model, pairing=pairing)
        if llm is not None:
            advice, rejected, used_rules = ground(llm, sheet, rules)
            source, used_model = ("claude+rules" if used_rules else "claude"), model
            if used_rules:
                notes.append("Some parts came from rule-based coaching where Claude's advice wasn't grounded "
                             "in the measured facts.")
    return Coaching(**advice.model_dump(), source=source, model=used_model,
                    generated=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    facts_hash=facts_hash(sheet), facts=sheet, notes=notes, rejected=rejected)


# ------------------------------------------------------------------------------------- chat
# Follow-up questions about the performance. The coach is told where the viewer is in the video
# (the playhead and the selected moment) and answers from the same measured facts, with the same
# grounding rule: every number in a reply must come from a fact or from the viewer's context.
CHAT_SYSTEM = """You are a dance coach in a chat beside a side-by-side player: the reference \
choreography and the dancer's cover. An analysis tool compared the two videos pose by pose and measured \
the facts below; you do not see the videos. Each question comes with where the dancer is in the video \
(seconds, in the player's timeline) and which flagged moment, if any, that is.

How to answer:
- Answer from the facts only, and list the ids of the facts you used in fact_ids. If the facts can't \
answer the question, say so briefly and suggest what to watch for in the player instead.
- Any number you write must appear in a fact you cite or in the viewer context. Use at most one number.
- "this", "here" and "now" mean the moment the dancer is looking at. Talk to the dancer as "you".
- Left and right in the facts are already the dancer's own sides. Keep them exactly as written.
- Be direct: start with what to do, as an instruction with a concrete body cue ("Bring your feet \
together on the step."). No preamble, no restating the question, no summary of the measurements.
- Keep it short: one or two sentences, under 35 words. Give the most important fix; add a second only \
if it is just as important. The player already shows the details.
- Mention a caveat only if it changes the advice, in a few words.
- Only discuss this performance and how to improve it."""

CHAT_SCHEMA = _obj({"text": {"type": "string"}, "fact_ids": {"type": "array", "items": {"type": "string"}}})
MAX_CHAT_TURNS = 20


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)


class ChatReply(BaseModel):
    text: str
    fact_ids: list[str] = Field(default_factory=list)
    source: Literal["claude", "rules"]
    model: Optional[str] = None
    moment: Optional[int] = None  # the flagged moment the answer is about (1-based), if any
    notes: list[str] = Field(default_factory=list)


def focus_moment(sheet: FactSheet, time: Optional[float], moment: Optional[int]) -> Optional[int]:
    """The flagged moment the viewer means: the selected one, else the one under the playhead."""
    if moment is not None and any(m.moment == moment for m in sheet.moments):
        return moment
    if time is not None:
        for m in sheet.moments:
            if m.start <= time < m.end:
                return m.moment
    return None


def _viewer_context(sheet: FactSheet, time: Optional[float], focus: Optional[int]) -> tuple[str, tuple[float, ...]]:
    """One line saying where the viewer is, and the numbers it shows (they count as grounded)."""
    numbers: list[float] = []
    parts = []
    if time is not None:
        parts.append(f"The dancer is at {time:.1f} s in the player.")
        numbers.append(round(time, 1))
    m = next((m for m in sheet.moments if m.moment == focus), None)
    if m:
        start, end = _moment_times(m)
        parts.append(f"That is flagged moment {m.moment} ({start:.1f}-{end:.1f} s).")
        numbers += [start, end, m.moment]
    elif sheet.moments:
        parts.append("That is not inside a flagged moment.")
    else:
        parts.append("Nothing was flagged in this performance.")
    return " ".join(parts), tuple(numbers)


def rule_reply(sheet: FactSheet, focus: Optional[int], note: Optional[str] = None) -> ChatReply:
    """Answer without Claude: the rule-based tips for the moment in view, or the overall priorities."""
    rules = rule_advice(sheet)
    advice = next((m for m in rules.moments if m.moment == focus), None)
    if advice:
        text = f"Moment {advice.moment}: {advice.headline}.\n" + "\n".join(f"• {t.text}" for t in advice.tips)
        tips = advice.tips
    else:
        text = rules.summary + ("\n" + "\n".join(f"• {t.text}" for t in rules.priorities) if rules.priorities else "")
        tips = rules.priorities
    return ChatReply(text=text, fact_ids=[i for t in tips for i in t.fact_ids], source="rules",
                     moment=focus, notes=[note] if note else [])


def chat(results: Results, poses: dict, history: list[ChatTurn], time: Optional[float] = None,
         moment: Optional[int] = None, use_llm: Optional[bool] = None, client=None,
         model: str = MODEL, pairing: Optional[Pairing] = None) -> ChatReply:
    """Reply to the last user turn in `history`, knowing where the viewer is in the video."""
    if not history or history[-1].role != "user":
        raise ValueError("The conversation must end with a question.")
    sheet = build_facts(results, poses)
    focus = focus_moment(sheet, time, moment)
    if use_llm is None:
        use_llm = os.environ.get("DANCECV_COACH_LLM", "1") != "0"
    if not use_llm:
        return rule_reply(sheet, focus, "Claude chat is turned off (DANCECV_COACH_LLM=0); showing rule-based tips.")

    context, context_numbers = _viewer_context(sheet, time, focus)
    turns = history[-MAX_CHAT_TURNS:]
    while turns and turns[0].role != "user":  # the API needs the conversation to start with the dancer
        turns = turns[1:]
    messages = [{"role": t.role, "content": t.text} for t in turns]
    messages[-1] = {"role": "user", "content": f"[{context}]\n\n{turns[-1].text}"}
    # The facts are the same for every message about this job: keep them in the cached system prompt.
    system = [{"type": "text", "text": CHAT_SYSTEM},
              {"type": "text", "text": (lambda n: n + "\n\n" if n else "")(pairing_note(pairing))
               + "Measured facts:\n" + _facts_prompt(sheet), "cache_control": {"type": "ephemeral"}}]
    fallback = "showing rule-based tips instead"
    text, notes = _ask_claude(client, model, system, messages, CHAT_SCHEMA, "low", fallback)
    if text is None:
        return rule_reply(sheet, focus, notes[0] if notes else None)
    try:
        data = json.loads(text)
        reply = Tip(text=str(data["text"]).strip(), fact_ids=[str(i) for i in data["fact_ids"]])
    except (ValueError, KeyError, TypeError):
        return rule_reply(sheet, focus, f"Claude's reply did not match the expected format; {fallback}.")

    facts = {f.id: f for f in sheet.all_facts()}
    cited = [i for i in reply.fact_ids if i in facts]
    allowed = [abs(x) for i in cited for x in _numbers(facts[i].text)] + [abs(x) for x in context_numbers]
    bad = next((x for x in _numbers(reply.text)
                if not (abs(x) in SMALL_COUNTS and float(x).is_integer())
                and not any(abs(abs(x) - a) <= 0.011 for a in allowed)), None)
    if bad is not None or not reply.text:
        why = f"it used the number {bad:g}, which isn't in the facts it cited" if bad is not None else "it was empty"
        return rule_reply(sheet, focus, f"Claude's answer was set aside because {why}; {fallback}.")
    return ChatReply(text=reply.text, fact_ids=cited, source="claude", model=model, moment=focus)
