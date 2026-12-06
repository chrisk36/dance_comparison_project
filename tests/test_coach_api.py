"""Coaching endpoints (rule-based: DANCECV_COACH_LLM=0, so no network)."""
import json
import time

import pytest
from fastapi.testclient import TestClient

import server.app as app_mod
from tests.test_coach import bent_arms, make_case
from tests.test_explain import dancer


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DANCECV_COACH_LLM", "0")
    jobs = tmp_path / "jobs"
    d = jobs / "abc123"
    d.mkdir(parents=True)
    ref = dancer()
    results, poses = make_case(ref, bent_arms(ref, ("l", "r")))
    (d / "results.json").write_text(results.to_json())
    (d / "poses.json").write_text(json.dumps(poses))
    (d / "status.json").write_text(json.dumps({"job_id": "abc123", "status": "done", "progress": 1.0}))
    monkeypatch.setattr(app_mod, "JOBS_DIR", jobs)
    app_mod._jobs.clear()
    app_mod._coaching_errors.clear()
    c = TestClient(app_mod.app)
    c.job_dir = d
    return c


def wait(client):
    for _ in range(200):
        r = client.get("/api/jobs/abc123/coaching").json()
        if r["status"] != "running":
            return r
        time.sleep(0.01)
    raise AssertionError("coaching did not finish")


def test_generate_cache_and_staleness(client):
    assert client.get("/api/jobs/abc123/coaching").json() == {"status": "none"}
    assert client.post("/api/jobs/abc123/coaching", json={}).json()["status"] in ("running", "done")
    r = wait(client)
    assert r["status"] == "done" and not r["stale"]
    c = r["coaching"]
    assert c["source"] == "rules" and c["moments"] and c["facts"]["moments"]
    first = (client.job_dir / "coaching.json").stat().st_mtime_ns

    # Up to date: a second request reuses it.
    assert client.post("/api/jobs/abc123/coaching", json={}).json() == {"status": "done"}
    assert (client.job_dir / "coaching.json").stat().st_mtime_ns == first

    # Re-scored with different results: the cached coaching is stale until regenerated.
    res = json.loads((client.job_dir / "results.json").read_text())
    res["segments"] = res["segments"][:0]
    (client.job_dir / "results.json").write_text(json.dumps(res))
    assert client.get("/api/jobs/abc123/coaching").json()["stale"] is True
    client.post("/api/jobs/abc123/coaching", json={})
    r = wait(client)
    assert not r["stale"] and r["coaching"]["moments"] == []


def test_needs_pose_data(client):
    (client.job_dir / "poses.json").unlink()
    assert client.post("/api/jobs/abc123/coaching", json={}).status_code == 409


def test_unknown_job(client):
    assert client.get("/api/jobs/nope/coaching").status_code == 404
