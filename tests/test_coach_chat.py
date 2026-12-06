"""Coach chat: knows where the viewer is, answers from the measured facts, falls back to rules."""
import json

import pytest
from fastapi.testclient import TestClient

import server.app as app_mod
from dancecv.coach import ChatTurn, chat, focus_moment
from dancecv.facts import build as build_facts
from tests.test_coach import FakeClient, bent_arms, make_case
from tests.test_explain import dancer


@pytest.fixture(scope="module")
def case():
    ref = dancer()
    results, poses = make_case(ref, bent_arms(ref, ("l", "r")))
    sheet = build_facts(results, poses)
    assert sheet.moments, "the case needs a flagged moment"
    return results, poses, sheet


def ask(text):
    return [ChatTurn(role="user", text=text)]


def test_focus_is_the_selected_moment_else_the_one_under_the_playhead(case):
    _, _, sheet = case
    m = sheet.moments[0]
    inside = (m.start + m.end) / 2
    assert focus_moment(sheet, inside, None) == m.moment
    assert focus_moment(sheet, m.end + 100, None) is None
    assert focus_moment(sheet, m.end + 100, m.moment) == m.moment
    assert focus_moment(sheet, inside, 999) == m.moment  # unknown selection: use the playhead


def test_claude_answer_knows_where_the_viewer_is(case):
    results, poses, sheet = case
    m = sheet.moments[0]
    fact = m.facts[0]
    client = FakeClient({"text": "Here your arms fold too much: reach longer through the elbows.",
                         "fact_ids": [fact.id]})
    history = [ChatTurn(role="user", text="hi"), ChatTurn(role="assistant", text="Hello!"),
               ChatTurn(role="user", text="What am I doing wrong here?")]
    r = chat(results, poses, history, time=m.start, use_llm=True, client=client)
    assert (r.source, r.moment, r.fact_ids) == ("claude", m.moment, [fact.id])
    kw = client.calls[0]
    assert [x["role"] for x in kw["messages"]] == ["user", "assistant", "user"]
    last = kw["messages"][-1]["content"]
    assert f"flagged moment {m.moment}" in last and last.endswith("What am I doing wrong here?")
    assert kw["output_config"]["effort"] == "low"
    assert kw["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert fact.id in kw["system"][-1]["text"]


def test_numbers_from_the_viewer_context_are_allowed(case):
    results, poses, sheet = case
    m = sheet.moments[0]
    t = round(m.start + 0.3, 1)
    client = FakeClient({"text": f"At {t:.1f} s you are fine.", "fact_ids": []})
    assert chat(results, poses, ask("now?"), time=t, use_llm=True, client=client).source == "claude"


def test_invented_numbers_fall_back_to_rules(case):
    results, poses, sheet = case
    m = sheet.moments[0]
    client = FakeClient({"text": "Your elbow is 73.4 degrees off.", "fact_ids": [m.facts[0].id]})
    r = chat(results, poses, ask("how far off?"), moment=m.moment, use_llm=True, client=client)
    assert r.source == "rules" and r.moment == m.moment
    assert "73.4" in r.notes[0] and f"Moment {m.moment}" in r.text


def test_failures_and_no_llm_give_rule_tips_for_the_moment_in_view(case):
    results, poses, sheet = case
    m = sheet.moments[0]
    r = chat(results, poses, ask("?"), moment=m.moment, use_llm=True, client=FakeClient(stop_reason="refusal"))
    assert r.source == "rules" and "declined" in r.notes[0]
    r = chat(results, poses, ask("?"), time=m.end + 100, use_llm=False)
    assert r.source == "rules" and r.moment is None and "turned off" in r.notes[0]


def test_must_end_with_a_question(case):
    results, poses, _ = case
    with pytest.raises(ValueError):
        chat(results, poses, [ChatTurn(role="assistant", text="hi")], use_llm=False)


def test_chat_endpoint(case, tmp_path, monkeypatch):
    results, poses, sheet = case
    monkeypatch.setenv("DANCECV_COACH_LLM", "0")
    d = tmp_path / "jobs" / "abc123"
    d.mkdir(parents=True)
    (d / "results.json").write_text(results.to_json())
    (d / "poses.json").write_text(json.dumps(poses))
    monkeypatch.setattr(app_mod, "JOBS_DIR", tmp_path / "jobs")
    client = TestClient(app_mod.app)
    m = sheet.moments[0]
    r = client.post("/api/jobs/abc123/chat", json={"messages": [{"role": "user", "text": "Why?"}],
                                                   "time": m.start, "moment": None})
    assert r.status_code == 200 and r.json()["moment"] == m.moment and r.json()["source"] == "rules"
    assert client.post("/api/jobs/abc123/chat", json={"messages": []}).status_code == 422
    assert client.post("/api/jobs/nope/chat", json={"messages": [{"role": "user", "text": "x"}]}).status_code == 404
