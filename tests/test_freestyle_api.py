"""Freestyle endpoints: save marks, validate spans, re-score in the background."""
import json
import time

import pytest
from fastapi.testclient import TestClient

import server.app as app_mod
from tests.test_calibration import results_json


@pytest.fixture
def client(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    (jobs / "abc123").mkdir(parents=True)
    (jobs / "abc123" / "alignment.json").write_text("{}")
    (jobs / "abc123" / "status.json").write_text(json.dumps({"job_id": "abc123", "status": "done", "progress": 1.0}))
    (jobs / "abc123" / "results.json").write_text(json.dumps({**results_json([70.0] * 50), "fps": 10.0}))
    monkeypatch.setattr(app_mod, "JOBS_DIR", jobs)
    app_mod._jobs.clear()
    calls = []

    def fake_run(alignment, out, params, debug, progress, **kw):
        calls.append(json.loads((out / "freestyle.json").read_text()))

    monkeypatch.setattr(app_mod, "run_from_alignment", fake_run)
    c = TestClient(app_mod.app)
    c.calls = calls
    return c


def wait_done(client):
    for _ in range(100):
        if client.get("/api/jobs/abc123").json()["status"] in ("done", "error"):
            return client.get("/api/jobs/abc123").json()
        time.sleep(0.01)
    raise AssertionError("re-score did not finish")


def test_defaults_when_nothing_marked(client):
    assert client.get("/api/jobs/abc123/freestyle").json() == {"auto_detect": True, "marked": [], "rejected_auto": []}


def test_marks_are_saved_and_rescored(client):
    body = {"auto_detect": True, "marked": [{"start": 1.0, "end": 2.5}], "rejected_auto": [{"start": 3, "end": 4}]}
    r = client.put("/api/jobs/abc123/freestyle", json=body)
    assert r.status_code == 200, r.text
    assert wait_done(client)["status"] == "done"
    assert client.calls == [body | {"rejected_auto": [{"start": 3.0, "end": 4.0}]}]
    assert client.get("/api/jobs/abc123/freestyle").json()["marked"] == [{"start": 1.0, "end": 2.5}]


def test_spans_outside_clip_are_rejected(client):
    for bad in ({"start": 2.0, "end": 1.0}, {"start": -1, "end": 1}, {"start": 1, "end": 9.0}):  # clip is 5 s
        r = client.put("/api/jobs/abc123/freestyle", json={"marked": [bad]})
        assert r.status_code == 422, bad
    assert client.calls == []


def test_no_rescore_while_processing(client):
    app_mod._set("abc123", status="pose", progress=0.3)
    assert client.put("/api/jobs/abc123/freestyle", json={"marked": []}).status_code == 409
