"""Coaching with several dancers: the coach is told which pair it is about, per pairing, only when it matters."""
import json
import time

import pytest
from fastapi.testclient import TestClient

import server.app as app_mod
from dancecv import coach as coach_mod
from dancecv.coach import ChatTurn, Pairing, chat, coach, pairing_note
from dancecv.contract import DancerPair, Dancers, DancerTrack, VideoDancers
from dancecv.facts import build as build_facts
from tests.test_coach import FakeClient, bent_arms, good_reply, make_case
from tests.test_explain import dancer


def test_note_only_when_several_dancers():
    assert pairing_note(None) is None
    assert pairing_note(Pairing(reference=1, comparison=1, n_reference=1, n_comparison=1)) is None
    both = pairing_note(Pairing(reference=2, comparison=3, n_reference=3, n_comparison=3))
    assert "reference dancer 2 of 3" in both and "dancer 3 of 3 in the cover video" in both
    one_sided = pairing_note(Pairing(reference=1, comparison=2, n_reference=1, n_comparison=3))
    assert "the reference dancer" in one_sided and "dancer 2 of 3" in one_sided and "reference dancer 1" not in one_sided


@pytest.fixture(scope="module")
def case():
    ref = dancer()
    results, poses = make_case(ref, bent_arms(ref, ("l", "r")))
    return results, poses, build_facts(results, poses)


def test_advice_request_carries_the_pairing_only_for_several_dancers(case):
    results, poses, sheet = case
    multi = FakeClient(good_reply(sheet))
    coach(results, poses, use_llm=True, client=multi,
          pairing=Pairing(reference=1, comparison=2, n_reference=1, n_comparison=3))
    sent = multi.calls[0]["messages"][0]["content"]
    assert sent.startswith("Context: several people dance") and "dancer 2 of 3" in sent and "Measured facts:" in sent

    solo = FakeClient(good_reply(sheet))
    coach(results, poses, use_llm=True, client=solo, pairing=Pairing(reference=1, comparison=1, n_reference=1, n_comparison=1))
    assert solo.calls[0]["messages"][0]["content"].startswith("Measured facts:")  # unchanged for a solo dance


def test_chat_system_prompt_carries_the_pairing(case):
    results, poses, sheet = case
    fact = sheet.moments[0].facts[0]
    client = FakeClient({"text": "Reach longer through the elbows.", "fact_ids": [fact.id]})
    chat(results, poses, [ChatTurn(role="user", text="What should I fix?")], use_llm=True, client=client,
         pairing=Pairing(reference=2, comparison=2, n_reference=2, n_comparison=2))
    block = client.calls[0]["system"][-1]
    assert block["text"].startswith("Context: several people dance") and fact.id in block["text"]
    assert block["cache_control"] == {"type": "ephemeral"}


# --- endpoints: coaching is generated, cached and chatted per pairing ----------------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DANCECV_COACH_LLM", "0")
    jobs = tmp_path / "jobs"
    root = jobs / "abc123"
    ref = dancer()
    seen = []
    for d, comp in ((root, bent_arms(ref, ("l", "r"))), (root / "pairs" / "0-1", bent_arms(ref, ("l",)))):
        d.mkdir(parents=True)
        results, poses = make_case(ref, comp)
        (d / "results.json").write_text(results.to_json())
        (d / "poses.json").write_text(json.dumps(poses))
    track = lambda i: DancerTrack(id=i, label=f"Dancer {i + 1}", presence=1.0, centre=[])  # noqa: E731
    dancers = Dancers(reference=VideoDancers(max_people=1, dancers=[track(0)]),
                      comparison=VideoDancers(max_people=2, dancers=[track(0), track(1)]), primary="0-0",
                      pairs=[DancerPair(reference=0, comparison=0), DancerPair(reference=0, comparison=1)])
    (root / "dancers.json").write_text(dancers.model_dump_json())
    (root / "status.json").write_text(json.dumps({"job_id": "abc123", "status": "done", "progress": 1.0}))
    monkeypatch.setattr(app_mod, "JOBS_DIR", jobs)
    app_mod._jobs.clear()
    app_mod._coaching_errors.clear()
    app_mod._coaching_running.clear()
    original_coach, original_chat = coach_mod.coach, coach_mod.chat
    monkeypatch.setattr(coach_mod, "coach", lambda *a, **kw: (seen.append(("coach", kw.get("pairing"))), original_coach(*a, **kw))[1])
    monkeypatch.setattr(coach_mod, "chat", lambda *a, **kw: (seen.append(("chat", kw.get("pairing"))), original_chat(*a, **kw))[1])
    c = TestClient(app_mod.app)
    c.root, c.seen = root, seen
    return c


def wait(client, pair):
    for _ in range(300):
        r = client.get("/api/jobs/abc123/coaching", params={"pair": pair} if pair else {}).json()
        if r["status"] != "running":
            return r
        time.sleep(0.01)
    raise AssertionError("coaching did not finish")


def test_each_pairing_has_its_own_coaching_and_the_coach_knows_which(client):
    assert client.get("/api/jobs/abc123/coaching", params={"pair": "0-1"}).json() == {"status": "none"}
    client.post("/api/jobs/abc123/coaching", params={"pair": "0-1"}, json={})
    other = wait(client, "0-1")
    assert other["status"] == "done"
    assert (client.root / "pairs" / "0-1" / "coaching.json").exists() and not (client.root / "coaching.json").exists()
    assert client.get("/api/jobs/abc123/coaching").json() == {"status": "none"}  # the primary pairing is untouched
    assert client.seen[-1] == ("coach", Pairing(reference=1, comparison=2, n_reference=1, n_comparison=2))

    client.post("/api/jobs/abc123/coaching", json={})  # no pair = the primary one
    primary = wait(client, None)
    assert primary["status"] == "done"
    assert client.seen[-1] == ("coach", Pairing(reference=1, comparison=1, n_reference=1, n_comparison=2))
    assert primary["coaching"]["facts_hash"] != other["coaching"]["facts_hash"]  # different dancers, different facts


def test_chat_is_about_the_selected_pairing(client):
    r = client.post("/api/jobs/abc123/chat", params={"pair": "0-1"},
                    json={"messages": [{"role": "user", "text": "What should I fix?"}], "time": 1.0})
    assert r.status_code == 200
    assert client.seen[-1] == ("chat", Pairing(reference=1, comparison=2, n_reference=1, n_comparison=2))
